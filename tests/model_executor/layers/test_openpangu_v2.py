# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.openpangu_v2 import (
    OpenPanguMHC,
    OpenPanguMoME,
    OpenPanguReferenceMLA,
)
from vllm.transformers_utils.configs.openpangu_v2 import OpenPanguV2Config


def _config():
    return OpenPanguV2Config(
        num_hidden_layers=2,
        dsa_layers=[0],
        swa_layers=[1],
        sliding_window_list=[4],
        hidden_size=16,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        num_attention_heads=2,
        index_head_dim=8,
        index_n_heads=2,
        index_topk=3,
        param_sink_number=2,
        rope_theta=6400000.0,
        rope_interleave=False,
        rms_norm_eps=1e-5,
        mhc_num_stream=4,
        mhc_recur_norm=20,
        router_sliding_window=3,
    )


@torch.no_grad()
def test_mhc_mixing():
    cfg = _config()
    mhc = OpenPanguMHC(cfg)
    merge = OpenPanguMHC(cfg, merge=True)
    for module in (mhc, merge):
        for p in module.parameters():
            p.zero_()
    x = torch.randn(7, 4, 16)
    y, post, mix = mhc(x)
    torch.testing.assert_close(y, x.sum(1) * (0.5 + 1e-6))
    torch.testing.assert_close(merge(x), x.sum(1) * 0.5)
    torch.testing.assert_close(mix, torch.full_like(mix, 0.25))
    torch.testing.assert_close(post, torch.ones_like(post))
    # Non-symmetric mixing catches accidental transposition of the skip path.
    mix = torch.eye(4).roll(1, 1).expand(7, -1, -1)
    torch.testing.assert_close(mhc.expand(x, y, post, mix), x.roll(1, 1) + y[:, None])


@torch.no_grad()
def test_mome_matches_grouped_conv():
    op = OpenPanguMoME(5, 3)
    op.weight.normal_()
    x = torch.randn(9, 5)
    a, history = op(x[:1])
    b, tail = op(x[1:], history)
    ref = F.conv1d(F.pad(x.T[None], (2, 0)), op.weight, groups=5)
    torch.testing.assert_close(torch.cat((a, b)), x + ref[0].T)
    torch.testing.assert_close(tail, x[-2:])
    with pytest.raises(ValueError):
        op(x, tail[:1])


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("interleaved", [False, True])
@torch.no_grad()
def test_attention_chunk_decode_parity(layer, interleaved):
    torch.manual_seed(1234)
    cfg = _config()
    cfg.rope_interleave = interleaved
    attn = OpenPanguReferenceMLA(cfg, layer)
    for p in attn.parameters():
        p.normal_(0, 0.2)
    x = torch.randn(13, 16)
    whole, final = attn(x)
    state = None
    outs = []
    for chunk in x.split([1, 4, 2, 5, 1]):
        out, state = attn(chunk, state)
        outs.append(out)
    torch.testing.assert_close(whole, torch.cat(outs))
    assert state.length == 13
    assert len(state.latent) == (13 if layer == 0 else 3)
    for key in ("q_tail", "kv_tail", "out_tail", "latent", "rotary_key", "index_key"):
        torch.testing.assert_close(getattr(final, key), getattr(state, key))
    # Changing later positions must not affect a shared prefix.
    other, _ = attn(torch.cat((x[:5], -x[5:])))
    torch.testing.assert_close(whole[:5], other[:5])
