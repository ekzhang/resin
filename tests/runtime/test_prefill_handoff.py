from contextlib import closing, contextmanager

import pytest
import torch

from resin import BatchPhase, Engine, MemoryCacheStorage, SamplingParams
from resin.handoff import generate_greedy
from scripts.prefill_handoff import CONTEXT, TinyAttention


class RecordingAttention(TinyAttention):
    def __init__(self):
        super().__init__()
        self.plans = []

    def forward(self, plan):
        self.plans.append(plan)
        return super().forward(plan)


@contextmanager
def engine_pair(max_bytes=65536):
    producer, consumer = RecordingAttention(), RecordingAttention()
    with (
        closing(MemoryCacheStorage(max_bytes=max_bytes)) as store,
        Engine(
            producer,
            context_length=CONTEXT,
            prefix_cache=True,
            prefix_cache_storage=store,
            prefix_cache_storage_policy="write_through",
        ) as prefill,
        Engine(
            consumer,
            context_length=CONTEXT,
            prefix_cache=True,
            prefix_cache_storage=store,
        ) as decode,
    ):
        yield prefill, decode, producer, consumer


def uninterrupted(prompt):
    with Engine(TinyAttention(), context_length=CONTEXT) as baseline:
        request = baseline.submit(
            prompt, sampling_params=SamplingParams(max_output_tokens=4, temperature=0)
        )
        while baseline.has_work():
            baseline.step()
        return request.take_result()


@pytest.mark.parametrize(
    ("prompt", "max_bytes", "prefix"),
    [
        pytest.param([3, 1, 4, 1], 65536, 4, id="aligned"),
        pytest.param([3, 1, 4, 1, 5], 65536, 4, id="partial-page"),
        pytest.param([3, 1, 4, 1, 5], 0, 0, id="store-full"),
    ],
)
def test_handoff_preserves_kv_and_output(prompt, max_bytes, prefix):
    expected = uninterrupted(prompt)
    with engine_pair(max_bytes) as (prefill, decode, producer, consumer):
        result = generate_greedy(
            prefill, decode, prompt, max_output_tokens=4, cache_salt="tenant"
        )
        assert not prefill.has_work() and not decode.has_work()
        assert result.token_ids == expected
        assert result.decode_cached_tokens == prefix
        assert producer.plans[0].sampling_params[0].max_output_tokens == 1
        resume = consumer.plans[0]
        assert resume.sampling_params[0].max_output_tokens == 3
        assert resume.context_lengths.tolist() == [prefix]
        # Misses can split the consumer's prefill across multiple plans.
        replay = [
            token
            for plan in consumer.plans
            if plan.phase == BatchPhase.PREFILL
            for token in plan.token_ids.tolist()
        ]
        assert replay == prompt[prefix:] + expected[:1]
        if prefix:
            pages = resume.cache_groups[0].block_slab_ids.tolist()
            keys = consumer.keys[pages].flatten(0, 1)[:prefix]
            values = consumer.values[pages].flatten(0, 1)[:prefix]
            assert torch.equal(
                keys, producer.k[prompt[:prefix]] + producer.positions[:prefix]
            )
            assert torch.equal(values, producer.v[prompt[:prefix]])


def test_first_token_budget_and_stop_keep_the_consumer_idle():
    prompt = [3, 1, 4, 1, 5]
    expected = uninterrupted(prompt)
    with engine_pair() as (prefill, decode, _, consumer):
        one = generate_greedy(prefill, decode, prompt, max_output_tokens=1)
        assert one.token_ids == expected[:1]
        assert one.decode_cached_tokens is None
        stopped = generate_greedy(
            prefill, decode, prompt, max_output_tokens=4, stop_token_ids=expected[:1]
        )
        assert stopped == one
        assert not consumer.plans
        later = generate_greedy(
            prefill, decode, prompt, max_output_tokens=4, stop_token_ids=expected[1:2]
        )
        assert later.token_ids == expected[:2]


def test_reused_engines_keep_cache_namespaces_separate():
    # Disable backing storage so only the consumer's own prefixes can hit.
    with engine_pair(max_bytes=0) as (prefill, decode, _, _):
        results = [
            generate_greedy(
                prefill, decode, [3, 1, 4, 1], max_output_tokens=3, cache_salt=salt
            )
            for salt in ("alice", "bob", "alice")
        ]
        assert [result.decode_cached_tokens for result in results] == [0, 0, 4]
        assert results[0].token_ids == results[1].token_ids == results[2].token_ids


def test_rejects_invalid_handoffs_before_producer_execution():
    with engine_pair() as (prefill, decode, producer, _):
        with pytest.raises(ValueError, match="distinct"):
            generate_greedy(prefill, prefill, [1, 2], max_output_tokens=2)
        with pytest.raises(ValueError, match="positive"):
            generate_greedy(prefill, decode, [1, 2], max_output_tokens=0)
        with pytest.raises(ValueError, match="context_length"):
            generate_greedy(prefill, decode, [1, 2], max_output_tokens=CONTEXT)
        other = decode.submit([5, 6])
        with pytest.raises(ValueError, match="idle"):
            generate_greedy(prefill, decode, [1, 2], max_output_tokens=2)
        assert decode.cancel(other)
        assert not producer.plans


def test_rejected_forward_does_not_leave_an_unreachable_request():
    class RejectOnce(TinyAttention):
        reject = True

        def forward(self, plan):
            if self.reject:
                self.reject = False
                raise RuntimeError("retryable forward failure")
            return super().forward(plan)

    with Engine(RejectOnce()) as prefill, Engine(TinyAttention()) as decode:
        with pytest.raises(RuntimeError, match="retryable forward failure"):
            generate_greedy(prefill, decode, [1, 2], max_output_tokens=2)
        assert not prefill.has_work()
        result = generate_greedy(prefill, decode, [1, 2], max_output_tokens=2)
        assert len(result.token_ids) == 2
