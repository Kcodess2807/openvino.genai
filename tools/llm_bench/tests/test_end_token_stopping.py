# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

LLM_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(LLM_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_BENCH_ROOT))

openvino_genai = pytest.importorskip("openvino_genai")

from task.text_generation import genai_generation_config_setup  # noqa: E402
from task.visual_language_generation_chat import GenAIVLMGenerationChatAdapter  # noqa: E402


def _fake_model():
    return SimpleNamespace(
        get_generation_config=lambda: openvino_genai.GenerationConfig(),
        get_tokenizer=lambda: None,
    )


@pytest.mark.parametrize("end_token_stopping, expected_ignore_eos", [(True, False), (False, True)])
def test_text_generation_honors_end_token_stopping(end_token_stopping, expected_ignore_eos):
    args = {"seed": 42, "num_beams": 1, "infer_count": 32, "end_token_stopping": end_token_stopping}
    gen_config = genai_generation_config_setup(_fake_model(), 32, args)
    assert gen_config.ignore_eos is expected_ignore_eos


@pytest.mark.parametrize("end_token_stopping, expected_ignore_eos", [(True, False), (False, True)])
def test_vlm_chat_honors_end_token_stopping(end_token_stopping, expected_ignore_eos):
    args = {
        "num_beams": 1,
        "infer_count": 32,
        "pruning_ratio": None,
        "relevance_weight": None,
        "end_token_stopping": end_token_stopping,
    }
    gen_config = GenAIVLMGenerationChatAdapter(_fake_model(), args).setup_generation_config()
    assert gen_config.ignore_eos is expected_ignore_eos
