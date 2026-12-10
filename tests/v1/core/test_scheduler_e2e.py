# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm import LLM

MODEL = "vllm-project/tiny-random-LlamaForCausalLM"
PROMPT = "Hello my name is Robert and I"


@pytest.fixture(scope="module")
def llm() -> LLM:
    return LLM(
        MODEL,
        enforce_eager=True,
        enable_prefix_caching=True,
        long_prefill_token_threshold=2,
        max_num_batched_tokens=6,
        max_num_seqs=3,
        block_size=16,
    )


def test_concurrent_partial_prefill(llm):
    outputs = llm.generate([PROMPT] * 3)
    assert len(outputs) == 3
    for output in outputs:
        assert len(output.outputs) == 1


def test_prefix_cache_stats_is_recorded(llm):
    # 17 tokens will make sure first 16 tokens are cached in a block
    input_tokens = {"prompt_token_ids": [101] * 17}
    _ = llm.generate([input_tokens])
    outputs = llm.generate([input_tokens])
    assert outputs[0].num_cached_tokens == 16


@pytest.mark.parametrize(
    "enabled,predictive", [(False, True), (True, False), (True, True)]
)
def test_raas_completes_requests_through_llm(vllm_runner, enabled, predictive):
    from vllm import SamplingParams

    with vllm_runner(
        MODEL,
        enforce_eager=True,
        max_model_len=256,
        max_num_seqs=4,
        additional_config={"raas": {"enabled": enabled, "predictive": predictive}},
    ) as runner:
        outputs = runner.llm.generate(
            [PROMPT] * 12,
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        )
    assert len(outputs) == 12
    assert len({output.request_id for output in outputs}) == 12
    assert all(len(output.outputs[0].token_ids) == 8 for output in outputs)
