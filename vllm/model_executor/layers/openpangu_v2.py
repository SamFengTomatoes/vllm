# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenPangu V2 checkpoint-native operations for eager inference and calibration.

The reference path takes one unpadded request at a time. State belongs to the
caller, never to the module, so independent requests can share the same weights.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from vllm.transformers_utils.configs.openpangu_v2 import OpenPanguV2Config


class OpenPanguMHC(nn.Module):
    """Mix residual streams before and after an attention or FFN sublayer."""

    def __init__(self, config: OpenPanguV2Config, *, merge: bool = False):
        super().__init__()
        self.streams = s = config.mhc_num_stream
        self.steps = config.mhc_recur_norm
        self.eps = 1e-6
        self.norm_eps = config.rms_norm_eps if merge else self.eps
        self.merge = merge
        dim = s * config.hidden_size
        width = s if merge else s * (2 + s)
        self.phi = nn.Linear(dim, width, bias=False, dtype=torch.float32)
        self.norm_gamma = nn.Parameter(torch.empty(dim, dtype=torch.float32))
        if merge:
            self.branch_alpha_pre = nn.Parameter(torch.empty(1, dtype=torch.float32))
            self.branch_beta_pre = nn.Parameter(torch.empty(s, dtype=torch.float32))
        else:
            self.branch_alpha = nn.Parameter(torch.empty(3, dtype=torch.float32))
            self.branch_beta = nn.Parameter(torch.empty(width, dtype=torch.float32))

    def _sinkhorn(self, scores: torch.Tensor) -> torch.Tensor:
        mix = scores.softmax(-1) + self.eps
        mix = mix / (mix.sum(-2, keepdim=True) + self.eps)
        for _ in range(self.steps - 1):
            mix = mix / (mix.sum(-1, keepdim=True) + self.eps)
            mix = mix / (mix.sum(-2, keepdim=True) + self.eps)
        return mix

    def forward(self, streams: torch.Tensor):
        s = self.streams
        flat = streams.flatten(-2).float()
        norm = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        logits = F.linear(norm * self.norm_gamma, self.phi.weight.float())
        if self.merge:
            gates = (logits * self.branch_alpha_pre + self.branch_beta_pre).sigmoid()
            return (streams.float() * gates.unsqueeze(-1)).sum(-2).to(streams.dtype)

        widths = (s, s, s * s)
        pre, post, residual = logits.split(widths, dim=-1)
        b0, b1, b2 = self.branch_beta.split(widths)
        pre = (pre * self.branch_alpha[0] + b0).sigmoid() + self.eps
        post = 2 * (post * self.branch_alpha[1] + b1).sigmoid()
        residual = (residual * self.branch_alpha[2] + b2).unflatten(-1, (s, s))
        x = (streams.float() * pre.unsqueeze(-1)).sum(-2)
        return x.to(streams.dtype), post, self._sinkhorn(residual)

    @staticmethod
    def expand(
        streams: torch.Tensor,
        output: torch.Tensor,
        post: torch.Tensor,
        mix: torch.Tensor,
    ) -> torch.Tensor:
        # Matrix rows are input streams and columns are destination streams.
        skip = mix.transpose(-2, -1) @ streams.float()
        return (skip + post.unsqueeze(-1) * output.float().unsqueeze(-2)).to(
            streams.dtype
        )


class OpenPanguMoME(nn.Module):
    """Depthwise causal convolution with a residual and an explicit raw input tail."""

    def __init__(self, channels: int, width: int):
        super().__init__()
        if width < 1:
            raise ValueError("MoME width must be positive")
        self.weight = nn.Parameter(torch.empty(channels, 1, width))

    def forward(self, x: torch.Tensor, history: torch.Tensor | None = None):
        width = self.weight.shape[-1]
        shape = (width - 1, self.weight.shape[0])
        if history is None:
            history = x.new_zeros(shape)
        if history.shape != shape:
            raise ValueError("MoME state does not match the configured width/channels")
        inputs = torch.cat((history, x))
        # A three-tap sum avoids a grouped convolution launch for every channel.
        filtered = torch.zeros_like(x, dtype=torch.float32)
        for i in range(width):
            filtered.addcmul_(
                inputs[i : i + len(x)].float(), self.weight[:, 0, i].float()
            )
        return x + filtered.to(x.dtype), inputs[len(x) :].clone()


@dataclass
class OpenPanguState:
    length: int
    q_tail: torch.Tensor
    kv_tail: torch.Tensor
    out_tail: torch.Tensor
    latent: torch.Tensor
    rotary_key: torch.Tensor
    index_key: torch.Tensor | None


def _rotate(x: torch.Tensor, phase: torch.Tensor, interleaved: bool):
    if interleaved:
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    else:
        a, b = x.float().chunk(2, dim=-1)
    c, s = phase.cos(), phase.sin()
    left, right = a * c - b * s, b * c + a * s
    if interleaved:
        return torch.stack((left, right), -1).flatten(-2).to(x.dtype)
    return torch.cat((left, right), -1).to(x.dtype)


class OpenPanguIndexer(nn.Module):
    def __init__(self, cfg: OpenPanguV2Config):
        super().__init__()
        self.heads = cfg.index_n_heads
        self.dim = cfg.index_head_dim
        self.topk = cfg.index_topk
        self.interleave = cfg.rope_interleave
        self.wq_b = nn.Linear(cfg.q_lora_rank, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(cfg.hidden_size, self.dim, bias=False)
        self.k_norm = nn.RMSNorm(self.dim, eps=cfg.rms_norm_eps)
        self.weights_proj = nn.Linear(cfg.hidden_size, self.heads, bias=False)

    def forward(self, x, q, phase, past, mask):
        # The indexer rotates the leading channels, unlike the main MLA query.
        def rotate_first(t):
            d = phase.shape[-1] * 2
            rot = _rotate(t[..., :d], phase, self.interleave)
            return torch.cat((rot, t[..., d:]), dim=-1)

        k = rotate_first(self.k_norm(self.wk(x)).unsqueeze(1)).squeeze(1)
        if past is not None:
            k = torch.cat((past, k))
        if k.size(0) > self.topk:
            query = rotate_first(self.wq_b(q).view(-1, self.heads, self.dim))
            scores = (query.float() @ k.float().T).relu()
            scores = (scores * self.weights_proj(x).float().unsqueeze(-1)).sum(1)
            # ReLU often ties scores at zero. Use the threshold only, then
            # prefer earlier positions so masked future tokens cannot break ties.
            scores = scores.masked_fill(~mask, -torch.inf)
            cutoff = scores.topk(self.topk).values[:, -1:]
            above = scores > cutoff
            tied = scores == cutoff
            remaining = self.topk - above.sum(1, keepdim=True)
            mask = mask & (above | (tied & (tied.cumsum(1) <= remaining)))
        return k, mask


class OpenPanguReferenceMLA(nn.Module):
    """Unfused attention for short calibration samples and cache parity checks.

    This computes dense scores before applying the sparse mask. Long-context
    serving needs the paged NPU backend instead.
    """

    def __init__(self, cfg: OpenPanguV2Config, layer_idx: int):
        super().__init__()
        self.window = cfg.window_for_layer(layer_idx)
        self.cfg = cfg
        h, n = cfg.hidden_size, cfg.num_attention_heads
        r, k, v = cfg.qk_rope_head_dim, cfg.kv_lora_rank, cfg.v_head_dim
        self.scale = (cfg.qk_nope_head_dim + r) ** -0.5
        self.indexer = OpenPanguIndexer(cfg) if self.window is None else None
        self.q_a_proj = nn.Linear(h, cfg.q_lora_rank, bias=False)
        self.q_a_layernorm = nn.RMSNorm(cfg.q_lora_rank, eps=cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            cfg.q_lora_rank, n * (cfg.qk_nope_head_dim + r), bias=False
        )
        self.kv_a_proj_with_mqa = nn.Linear(h, k + r, bias=False)
        self.kv_a_layernorm = nn.RMSNorm(k, eps=cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(k, n * (cfg.qk_nope_head_dim + v), bias=False)
        self.o_proj = nn.Linear(n * v, h, bias=False)
        self.qa_conv = OpenPanguMoME(cfg.q_lora_rank, cfg.router_sliding_window)
        self.compresskv_conv = OpenPanguMoME(k, cfg.router_sliding_window)
        self.o_conv = OpenPanguMoME(n * v, cfg.router_sliding_window)
        self.param_sink_compressed_kv = nn.Parameter(
            torch.empty(cfg.param_sink_number, k)
        )
        self.param_sink_k_pe = nn.Parameter(torch.empty(cfg.param_sink_number, r))

    def forward(self, x: torch.Tensor, state: OpenPanguState | None = None):
        cfg = self.cfg
        d, r = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
        n, v = cfg.num_attention_heads, cfg.v_head_dim
        start = 0 if state is None else state.length
        end = start + len(x)
        pos = torch.arange(start, end, device=x.device)
        theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
        freq = theta ** (-torch.arange(0, r, 2, device=x.device).float() / r)
        phase = pos[:, None, None].float() * freq
        q, qt = self.qa_conv(self.q_a_proj(x), None if state is None else state.q_tail)
        q = self.q_a_layernorm(q)
        qn, qr = self.q_b_proj(q).view(-1, n, d + r).split((d, r), -1)
        qr = _rotate(qr, phase, cfg.rope_interleave)
        kv, kr = self.kv_a_proj_with_mqa(x).split((cfg.kv_lora_rank, r), -1)
        kv, kt = self.compresskv_conv(kv, None if state is None else state.kv_tail)
        kv = self.kv_a_layernorm(kv)
        kr = _rotate(kr.unsqueeze(1), phase, cfg.rope_interleave).squeeze(1)
        if state is not None:
            kv = torch.cat((state.latent, kv))
            kr = torch.cat((state.rotary_key, kr))
        distance = pos[:, None] - torch.arange(end - len(kv), end, device=x.device)
        mask = distance >= 0
        index_key = None
        if self.indexer is not None:
            index_key, mask = self.indexer(
                x, q, phase, None if state is None else state.index_key, mask
            )
        else:
            mask = mask & (distance < self.window)
        # Learned sinks always participate. They have no sequence positions.
        sink = self.kv_a_layernorm(self.param_sink_compressed_kv)
        kn, value = (
            self.kv_b_proj(torch.cat((sink, kv))).view(-1, n, d + v).split((d, v), -1)
        )
        keys = torch.cat((self.param_sink_k_pe, kr))
        scores = torch.bmm(qn.transpose(0, 1).float(), kn.permute(1, 2, 0).float())
        scores = scores + qr.transpose(0, 1).float() @ keys.float().T
        mask = F.pad(mask, (len(sink), 0), value=True)
        probs = (scores * self.scale).masked_fill(~mask, -torch.inf).softmax(-1)
        out = torch.bmm(probs, value.transpose(0, 1).float()).transpose(0, 1)
        out, ot = self.o_conv(
            out.flatten(1).to(x.dtype), None if state is None else state.out_tail
        )
        if self.window is not None:
            first = max(0, len(kv) - self.window + 1)
            kv, kr = kv[first:].clone(), kr[first:].clone()
        return self.o_proj(out), OpenPanguState(end, qt, kt, ot, kv, kr, index_key)


class OpenPanguReferenceMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class OpenPanguReferenceMoE(nn.Module):
    """Unpacked experts for per-layer calibration, with checkpoint tensor names."""

    def __init__(self, cfg: OpenPanguV2Config):
        super().__init__()
        h, d = cfg.hidden_size, cfg.moe_intermediate_size
        self.topk = cfg.num_experts_per_tok
        self.scale = cfg.routed_scaling_factor
        self.renormalize = cfg.norm_topk_prob
        self.gate = nn.Linear(h, cfg.n_routed_experts, bias=False, dtype=torch.float32)
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(cfg.n_routed_experts, dtype=torch.float32)
        )
        self.shared_experts = OpenPanguReferenceMLP(h, d * cfg.n_shared_experts)
        self.experts = nn.ModuleList(
            OpenPanguReferenceMLP(h, d) for _ in range(cfg.n_routed_experts)
        )

    def route(self, router_input):
        scores = F.linear(router_input.float(), self.gate.weight.float()).sigmoid()
        # Bias influences expert choice but must not enter the output weights.
        ids = (scores + self.e_score_correction_bias).topk(self.topk).indices
        weights = scores.gather(1, ids)
        if self.renormalize:
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-20)
        return ids, weights * self.scale

    def forward(self, x, router_input):
        ids, weights = self.route(router_input)
        result = torch.zeros_like(x, dtype=torch.float32)
        # Group on the host once. This path intentionally avoids launching
        # kernels for experts with no calibration tokens.
        assignments = ids.cpu()
        for expert in assignments.unique().tolist():
            tokens, slots = (assignments == expert).nonzero(as_tuple=True)
            tokens, slots = tokens.to(x.device), slots.to(x.device)
            values = self.experts[expert](x.index_select(0, tokens))
            weighted = values.float() * weights[tokens, slots].unsqueeze(1)
            result.index_add_(0, tokens, weighted)
        return (self.shared_experts(x).float() + result).to(x.dtype)


class OpenPanguReferenceDecoderLayer(nn.Module):
    """One Flash decoder block with explicit state and unmerged HF weights."""

    def __init__(self, cfg: OpenPanguV2Config, layer_idx: int):
        super().__init__()
        h, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.attn_mhc_module = OpenPanguMHC(cfg)
        self.input_layernorm = nn.RMSNorm(h, eps=eps)
        self.self_attn = OpenPanguReferenceMLA(cfg, layer_idx)
        self.post_attention_layernorm = nn.RMSNorm(h, eps=eps)
        self.mlp_mhc_module = OpenPanguMHC(cfg)
        self.pre_mlp_layernorm = nn.RMSNorm(h, eps=eps)
        self.mlp = (
            OpenPanguReferenceMLP(h, cfg.intermediate_size)
            if layer_idx < cfg.first_k_dense_replace
            else OpenPanguReferenceMoE(cfg)
        )
        self.post_mlp_layernorm = nn.RMSNorm(h, eps=eps)
        self.block_post_layernorm = (
            nn.RMSNorm(h * cfg.mhc_num_stream, eps=eps)
            if layer_idx in cfg.block_post_layernorm_idx
            else None
        )

    def forward(self, streams: torch.Tensor, state: OpenPanguState | None = None):
        x, post, mix = self.attn_mhc_module(streams)
        out, state = self.self_attn(self.input_layernorm(x), state)
        streams = OpenPanguMHC.expand(
            streams, self.post_attention_layernorm(out), post, mix
        )
        x, post, mix = self.mlp_mhc_module(streams)
        norm = self.pre_mlp_layernorm
        if isinstance(self.mlp, OpenPanguReferenceMoE):
            router_input = F.rms_norm(
                x.float(), norm.normalized_shape, norm.weight.float(), norm.eps
            )
            out = self.mlp(norm(x), router_input)
        else:
            out = self.mlp(norm(x))
        streams = OpenPanguMHC.expand(streams, self.post_mlp_layernorm(out), post, mix)
        if self.block_post_layernorm is not None:
            streams = self.block_post_layernorm(streams.flatten(1)).view_as(streams)
        return streams, state
