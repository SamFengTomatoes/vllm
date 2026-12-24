# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from vllm.config.model_arch import ModelArchitectureConfig
from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.configs.openpangu_v2 import OpenPanguV2Config
from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)


def test_flash_hybrid_mla(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_MLA_DISABLE", "0")
    config = {
        "model_type": "openpangu_v2",
        "architectures": ["OpenPanguV2ForCausalLM"],
        "auto_map": {"AutoConfig": "configuration_openpangu_v2.OpenPanguV2Config"},
        "num_hidden_layers": 46,
        "num_nextn_predict_layers": 3,
        "num_attention_heads": 48,
        "vocab_size": 151552,
        "max_position_embeddings": 524288,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "hidden_size": 2560,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "dsa_layers": list(range(0, 46, 3)),
        "swa_layers": [i for i in range(46) if i % 3] + [46, 47, 48],
        "sliding_window": 512,
        "sliding_window_list": [512] * 30 + [2048] * 3,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    cfg = get_config(tmp_path, trust_remote_code=False)
    assert isinstance(cfg, OpenPanguV2Config)
    assert len(cfg.layer_types) == 46
    assert cfg.layer_types.count("full_attention") == 16
    assert cfg.window_for_layer(44) == 512
    assert cfg.window_for_layer(45) is None
    assert cfg.window_for_layer(46) == cfg.window_for_layer(48) == 2048
    arch = ModelArchConfigConvertorBase(cfg, cfg).convert()
    assert isinstance(arch, ModelArchitectureConfig)
    assert arch.is_deepseek_mla
    assert arch.head_size == 576
    assert arch.total_num_hidden_layers == 46
    assert arch.num_experts == 256
    assert OpenPanguV2Config.from_dict(cfg.to_dict()).layer_types == cfg.layer_types


@pytest.mark.parametrize(
    "dsa,swa,windows",
    [([0], [0, 1], [512, 512]), ([0], [1], []), ([0], [], []), ([0], [2], [512])],
)
def test_invalid_attention_layout(dsa, swa, windows):
    with pytest.raises(ValueError):
        OpenPanguV2Config(
            num_hidden_layers=2,
            dsa_layers=dsa,
            swa_layers=swa,
            sliding_window_list=windows,
        )
