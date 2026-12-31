"""Synchronous, single-request prefill and decode on two local Engines."""

from collections.abc import Sequence
from time import sleep
from typing import NamedTuple

from resin import Engine, SamplingParams


class HandoffResult(NamedTuple):
    token_ids: list[int]
    # None if generation ended on the producer, zero if the consumer had no hit.
    decode_cached_tokens: int | None


def generate_greedy(
    prefill: Engine,
    decode: Engine,
    token_ids: Sequence[int],
    *,
    max_output_tokens: int,
    stop_token_ids: Sequence[int] = (),
    cache_salt: str | None = None,
) -> HandoffResult:
    """Generate on two exclusively owned, idle Engines with compatible runners.

    Use the same model, cache representation and storage provider on both
    Engines. Set the producer's prefix_cache_storage_policy to "write_through"
    to make cold prompts eligible. Misses fall back to ordinary prefill.

    The consumer receives a new text request. Greedy sampling avoids any need
    to transfer RNG state. The caller owns both Engines and their storage.
    """
    if prefill is decode:
        raise ValueError("prefill and decode require distinct Engines")
    for engine in (prefill, decode):
        if engine.closed or engine.poisoned or engine.has_work():
            raise ValueError("both Engines must be open, healthy and idle")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("max_output_tokens must be a positive integer")
    prompt = list(token_ids)
    # Each output except the final one is a future input to the model.
    if (
        max_output_tokens > 1
        and len(prompt) + max_output_tokens - 1 > decode.context_length
    ):
        raise ValueError("requested generation exceeds decode context_length")

    def run(engine: Engine, tokens: list[int], count: int) -> tuple[list[int], int]:
        request = engine.submit(
            tokens,
            cache_salt=cache_salt,
            sampling_params=SamplingParams(
                max_output_tokens=count, stop_token_ids=stop_token_ids, temperature=0
            ),
        )
        # A completed request may still own pending writes. Drain the Engine
        # before the peer looks up its prefix or the caller reuses this Engine.
        try:
            while engine.has_work():
                if not engine.step(allow_overlap=False) and engine.next_phase() is None:
                    sleep(0.001)
            return request.take_result(), request.cached_tokens
        finally:
            # A rejected forward can leave a retryable request in the queue.
            # The caller never receives its lease, so retire it here.
            if not request.done and not engine.poisoned:
                engine.cancel(request)

    first, _ = run(prefill, prompt, 1)
    if max_output_tokens == 1 or first[0] in stop_token_ids:
        return HandoffResult(first, None)
    rest, cached = run(decode, prompt + first, max_output_tokens - 1)
    return HandoffResult(first + rest, cached)
