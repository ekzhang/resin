"""Run a local greedy handoff with a tiny CPU attention model.

python -m scripts.prefill_handoff --max-output-tokens 4 3 1 4 1 5
"""

import argparse
import math
from contextlib import closing

import numpy as np
import torch

from resin import (
    BatchPlan,
    CacheGroupLayout,
    CacheLayout,
    Engine,
    ForwardOutput,
    MemoryCacheStorage,
    ResourceBinding,
    RunnerConfig,
    SamplingParams,
)
from resin.handoff import generate_greedy

CONTEXT = 64
VOCAB = 64
WIDTH = 16
PAGE = 2


class TinyAttention:
    """One causal attention head, identical local weights and private KV pages."""

    def __init__(self):
        rng = torch.Generator().manual_seed(7)
        self.q, self.k, self.v = torch.randn(3, VOCAB, WIDTH, generator=rng)
        self.positions = torch.randn(CONTEXT, WIDTH, generator=rng)
        self.head = torch.randn(WIDTH, VOCAB, generator=rng)
        self.runner_config = RunnerConfig(
            continuation_prefill=True,
            cache_layout=CacheLayout(
                parent_capacity=CONTEXT // PAGE, groups=[CacheGroupLayout(PAGE)]
            ),
        )

    def bind_resources(self, binding: ResourceBinding) -> None:
        layout = binding.cache_layout
        assert layout is not None
        self.keys = torch.zeros(layout.parent_capacity + 1, PAGE, WIDTH)
        self.values = torch.zeros_like(self.keys)

    def cache_storage_buffers(self, groups, *, prefix_length):
        return tuple(
            {
                "k": self.keys[slab].view(torch.uint8),
                "v": self.values[slab].view(torch.uint8),
            }
            for _, blocks in groups
            for slab, _ in blocks
        )

    def forward(self, plan: BatchPlan) -> ForwardOutput:
        # A single request only needs logits for the final scheduled position.
        assert plan.num_sequences == 1
        group = plan.cache_groups[0]
        ids, positions = plan.token_ids.tolist(), plan.positions.tolist()
        rows = (group.append_slab_ids.tolist(), group.append_block_offsets.tolist())
        self.keys[rows] = self.k[ids] + self.positions[positions]
        self.values[rows] = self.v[ids]

        length = positions[-1] + 1
        pages = group.block_slab_ids.tolist()
        keys = self.keys[pages].flatten(0, 1)[:length]
        values = self.values[pages].flatten(0, 1)[:length]
        query = self.q[ids[-1]] + self.positions[positions[-1]]
        scores = (keys @ query) / math.sqrt(WIDTH)
        logits = (scores.softmax(dim=0) @ values) @ self.head
        return ForwardOutput(
            token_ids=np.array([logits.argmax().item()], dtype=np.uint32),
            token_indptr=np.array([0, 1], dtype=np.uint32),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="*", type=int, default=[3, 1, 4, 1, 5])
    parser.add_argument("--max-output-tokens", type=int, default=4)
    parser.add_argument("--storage-bytes", type=int, default=65536)
    parser.add_argument("--stop-token", type=int, action="append", default=[])
    args = parser.parse_args()
    if any(t < 0 or t >= VOCAB for t in args.prompt + args.stop_token):
        parser.error(f"token IDs must be in [0, {VOCAB})")
    if args.storage_bytes < 0:
        parser.error("--storage-bytes must be nonnegative")
    if not 1 <= args.max_output_tokens <= CONTEXT - len(args.prompt) + 1:
        parser.error(
            f"require a positive output budget within the {CONTEXT}-token context"
        )

    with Engine(TinyAttention(), context_length=CONTEXT) as baseline:
        request = baseline.submit(
            args.prompt,
            sampling_params=SamplingParams(
                max_output_tokens=args.max_output_tokens,
                stop_token_ids=args.stop_token,
                temperature=0,
            ),
        )
        while baseline.has_work():
            baseline.step()
        expected = request.take_result()

    with (
        closing(MemoryCacheStorage(max_bytes=args.storage_bytes)) as store,
        Engine(
            TinyAttention(),
            context_length=CONTEXT,
            prefix_cache=True,
            prefix_cache_storage=store,
            prefix_cache_storage_policy="write_through",
        ) as prefill,
        Engine(
            TinyAttention(),
            context_length=CONTEXT,
            prefix_cache=True,
            prefix_cache_storage=store,
        ) as decode,
    ):
        result = generate_greedy(
            prefill,
            decode,
            args.prompt,
            max_output_tokens=args.max_output_tokens,
            stop_token_ids=args.stop_token,
        )

    print(f"Single Engine: {expected}")
    print(f"Two Engines:   {result.token_ids}")
    print(f"Decode cached tokens: {result.decode_cached_tokens}")
    if result.token_ids != expected:
        raise SystemExit("Handoff diverged from the single-Engine result")


if __name__ == "__main__":
    main()
