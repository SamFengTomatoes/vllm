# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenPangu 2.0 Flash with tensor-parallel MLA and distributed MoE."""

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import get_ring_copy_spec
from vllm.model_executor.layers.openpangu_v2 import (
    OpenPanguIndexer,
    OpenPanguMHC,
    OpenPanguMoME,
    _rotate,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import IsHybrid, MixtureOfExperts
from vllm.model_executor.models.openpangu import (
    OpenPanguMLP,
    OpenPanguModel,
    OpenPanguMoE,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionBackend
from vllm.v1.attention.selector import get_attn_backend
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec


def _state_shapes(config):
    cfg = config.model_config.hf_text_config
    tp = config.parallel_config.tensor_parallel_size
    width = getattr(config, "uniform_decode_query_len", 1)
    if width not in (1, 4):
        raise ValueError("OpenPangu Flash requires zero or three speculative tokens")
    # Keep two raw convolution inputs plus the whole uncommitted verify step.
    cache = getattr(config, "cache_config", None)
    all_pages = getattr(cache, "mamba_cache_mode", None) == "all"
    rows = 6 if width == 4 or all_pages else 2
    return (
        (rows, cfg.q_lora_rank),
        (rows, cfg.kv_lora_rank),
        (rows, cfg.num_attention_heads * cfg.v_head_dim // tp),
    )


def _mome_slots(table, positions, offsets, block_size, width):
    """Read the scheduled end column on-device on every graph replay."""
    if offsets is None:
        last = positions.view(-1, width)[:, -1]
    else:
        last = positions.index_select(0, (offsets[1:] - 1).clamp_min(0).long())
    # Padding and near-limit speculative rows can carry dummy positions.
    col = last.long() // block_size
    valid = (col >= 0) & (col < table.size(1))
    col = col.clamp(0, table.size(1) - 1)
    ids = table.gather(1, col[:, None]).flatten()
    return torch.where(valid, ids.clamp_min(0), 0).int().contiguous()


class MoMEMetadataBuilder(AttentionMetadataBuilder):
    align = False

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        extra = vllm_config.additional_config or {}
        if extra.get("openpangu_paged_mla", False):
            if getattr(vllm_config, "uniform_decode_query_len", 1) == 4:
                return AttentionCGSupport.UNIFORM_BATCH
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return AttentionCGSupport.NEVER

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        mode = kv_cache_spec.mamba_cache_mode
        if mode not in ("none", "align", "all"):
            raise ValueError("OpenPangu MoME requires none, align or all")
        self.align = mode in ("align", "all")
        if mode == "all" and kv_cache_spec.block_size != 128:
            raise ValueError("OpenPangu all requires --mamba-block-size 128")
        if self.align and (
            kv_cache_spec.block_size != vllm_config.cache_config.block_size
            or kv_cache_spec.num_speculative_blocks
            or kv_cache_spec.num_prefill_checkpoint_blocks
        ):
            raise ValueError("OpenPangu requires aligned pages with in-page drafts")

    def build(
        self, common_prefix_len, common_attn_metadata, fast_build=False, **kwargs
    ):
        # Speculative rows live inside the same physical state page.
        # Keep the persistent block-table view. A copy made outside a captured
        # graph would leave the first batch's slot numbers frozen on replay.
        table = common_attn_metadata.block_table_tensor
        return table if self.align else table[:, 0]


class MoMEBackend(ShortConvAttentionBackend):
    @staticmethod
    def get_name():
        return "OPENPANGU_MOME"

    @staticmethod
    def get_builder_cls():
        return MoMEMetadataBuilder


class MoMEPages(nn.Module, MambaBase):
    def __init__(self, config, prefix):
        super().__init__()
        self.prefix = prefix
        self.shapes = _state_shapes(config)
        self.dtype = config.model_config.dtype
        self.kv_cache = ()
        config.compilation_config.static_forward_context[prefix] = self

    @property
    def mamba_type(self):
        return MambaAttentionBackendEnum.SHORT_CONV

    def get_attn_backend(self):
        return MoMEBackend

    def get_kv_cache_spec(self, vllm_config):
        # Generic MLA padding omits the index key stored in our KV pages.
        spec = super().get_kv_cache_spec(vllm_config)
        cfg = vllm_config.model_config.hf_text_config
        width = cfg.kv_lora_rank + cfg.qk_rope_head_dim + cfg.index_head_dim
        size = vllm_config.cache_config.block_size * width * self.dtype.itemsize
        if size < spec.real_page_size_bytes:
            raise ValueError("Increase block size to fit the MoME state")
        live = None
        if spec.mamba_cache_mode == "all":
            # Retain the committed predecessor and every page touched by
            # in-flight chunks, including any MTP lookahead. Older pages
            # are released by MambaManager.remove_skipped_blocks.
            flight = (
                vllm_config.max_in_flight_tokens + vllm_config.num_speculative_tokens
            )
            live = 1 + cdiv(flight, spec.block_size)
        return replace(
            spec,
            page_size_padded=size,
            num_speculative_blocks=0,
            active_checkpoint_blocks=live,
        )

    def get_state_shape(self):
        return self.shapes

    def get_state_dtype(self):
        return (self.dtype,) * 3


class OpenPanguPagedMLA(PluggableLayer):
    """Device implementation consumes latent, rotary and index cache planes."""

    def prepare_rotary(self, positions, theta, dim, interleaved, max_len):
        """Return raw phase when max_len is None, otherwise allow device RoPE."""
        freq = theta ** (
            -torch.arange(0, dim, 2, device=positions.device).float() / dim
        )
        return positions[:, None, None].float() * freq, _rotate

    def forward(self, layer, *args):
        raise NotImplementedError(
            "Paged OpenPangu MLA requires a device implementation"
        )


class OpenPanguSlotConv(PluggableLayer):
    """Reference implementation. An OOT device layer can consume packed batches."""

    def forward(self, op, x, pages, offsets, slots, flags):
        parts = []
        for i, (start, end) in enumerate(
            zip(offsets[:-1].tolist(), offsets[1:].tolist())
        ):
            slot = slots[i]
            y, tail = op(x[start:end], pages[slot] if flags[i] else None)
            pages[slot].copy_(tail)
            parts.append(y)
        return torch.cat(parts)


def _shard_rows(param, loaded):
    rank = get_tensor_model_parallel_rank()
    param.data.copy_(loaded.narrow(0, rank * param.shape[0], param.shape[0]))


def _cache_rows(cache, block_table, positions, write=None):
    # View only one block at a time: physical pages can include padding.
    k, v = cache
    block_size = k.shape[1]
    page = block_table[positions // block_size].long()
    offset = positions % block_size
    if write is None:
        return torch.cat(
            (k[page, offset].flatten(1), v[page, offset].flatten(1)), dim=-1
        )
    packed = F.pad(write, (0, 2 * k.size(-1) - write.shape[-1]))
    a, b = packed.chunk(2, -1)
    k[page, offset] = a.unsqueeze(1)
    v[page, offset] = b.unsqueeze(1)


class FlashMLA(nn.Module, AttentionLayerBase):
    """Store compressed KV, rotated key and optional index key in one paged row."""

    def __init__(self, config, idx, prefix):
        super().__init__()
        cfg = config.model_config.hf_text_config
        self.prefix = prefix
        self.cfg = cfg
        self.dtype = config.model_config.dtype
        self.backend = get_attn_backend(128, self.dtype, "auto", use_mla=False)
        self.window = cfg.window_for_layer(idx)
        self.mome = MoMEPages(config, prefix + ".mome")
        self.mome_block_size = config.cache_config.block_size
        self.checkpoint_all = (
            getattr(config.cache_config, "mamba_cache_mode", None) == "all"
        )
        self.decode_width = getattr(config, "uniform_decode_query_len", 1)
        self.conv = OpenPanguSlotConv()
        self.paged_mla = OpenPanguPagedMLA()
        self.max_model_len = getattr(config.model_config, "max_model_len", None)
        self.kv_cache = ()
        config.compilation_config.static_forward_context[prefix] = self
        h = cfg.hidden_size
        n = cfg.num_attention_heads
        tp = config.parallel_config.tensor_parallel_size
        if n % tp:
            raise ValueError("Number of query heads must divide evenly across TP")
        self.n = n // tp
        d, r, v, k = (
            cfg.qk_nope_head_dim,
            cfg.qk_rope_head_dim,
            cfg.v_head_dim,
            cfg.kv_lora_rank,
        )
        # One logical KV head. Keep a common page size across DSA and SWA.
        self.half = (k + r + cfg.index_head_dim) // 2
        self.indexer = OpenPanguIndexer(cfg) if self.window is None else None
        self.q_a_proj = nn.Linear(h, cfg.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(cfg.q_lora_rank, eps=cfg.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            cfg.q_lora_rank,
            n * (d + r),
            bias=False,
            quant_config=config.quant_config,
            prefix=prefix + ".q_b_proj",
        )
        self.kv_a_proj_with_mqa = nn.Linear(h, k + r, bias=False)
        self.kv_a_layernorm = RMSNorm(k, eps=cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(k, self.n * (d + v), bias=False)
        self.kv_b_proj.weight.weight_loader = _shard_rows
        self.o_proj = RowParallelLinear(
            n * v,
            h,
            bias=False,
            quant_config=config.quant_config,
            prefix=prefix + ".o_proj",
        )
        self.qa_conv = OpenPanguMoME(cfg.q_lora_rank, 3)
        self.compresskv_conv = OpenPanguMoME(k, 3)
        self.o_conv = OpenPanguMoME(self.n * v, 3)
        self.o_conv.weight.weight_loader = _shard_rows
        self.param_sink_compressed_kv = nn.Parameter(
            torch.empty(cfg.param_sink_number, k)
        )
        self.param_sink_k_pe = nn.Parameter(torch.empty(cfg.param_sink_number, r))

    def get_attn_backend(self):
        # The backend supplies block tables. MLA consumes the packed rows itself.
        return self.backend

    def get_kv_cache_spec(self, vllm_config):
        args = dict(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.half,
            dtype=self.dtype,
        )
        if self.window is not None:
            return SlidingWindowSpec(**args, sliding_window=self.window)
        return FullAttentionSpec(**args)

    def _attention(self, x, q, qn, qr, kv, kr, phase, start, table):
        cfg = self.cfg
        d, v, k = cfg.qk_nope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank
        stop = start + len(x)
        first = 0 if self.window is None else max(0, start - self.window + 1)
        pos = torch.arange(start, stop, device=x.device)
        past_index = None
        if start:
            prior = _cache_rows(
                self.kv_cache, table, torch.arange(first, start, device=x.device)
            )
            pk, pr, pi = prior.split((k, cfg.qk_rope_head_dim, cfg.index_head_dim), -1)
            kv = torch.cat((pk, kv))
            kr = torch.cat((pr, kr))
            if self.indexer is not None:
                past_index = pi
        dist = pos[:, None] - torch.arange(first, stop, device=x.device)
        mask = dist >= 0
        row = [kv[-len(x) :], kr[-len(x) :]]
        if self.indexer is not None:
            index, mask = self.indexer(x, q, phase, past_index, mask)
            row.append(index[-len(x) :])
        else:
            mask = mask & (dist < self.window)
        _cache_rows(self.kv_cache, table, pos, torch.cat(row, -1))
        sink = self.kv_a_layernorm(self.param_sink_compressed_kv)
        latent = torch.cat((sink, kv))
        rotary = torch.cat((self.param_sink_k_pe, kr))
        # Absorb the per-head K projection into Q. This keeps historical KV
        # compressed even when the context grows much larger than the chunk.
        wk, wv = self.kv_b_proj.weight.view(self.n, d + v, k).split((d, v), 1)
        query = torch.bmm(qn.transpose(0, 1).float(), wk.float())
        scores = query @ latent.float().T
        scores += qr.transpose(0, 1).float() @ rotary.float().T
        mask = F.pad(mask, (len(sink), 0), value=True)
        scores = (scores * (d + cfg.qk_rope_head_dim) ** -0.5).masked_fill(
            ~mask, -torch.inf
        )
        context = scores.softmax(-1) @ latent.float()
        return (
            torch.bmm(context, wv.float().transpose(1, 2))
            .transpose(0, 1)
            .flatten(1)
            .to(x.dtype)
        )

    def forward(self, x, positions):
        cfg = self.cfg
        context = get_forward_context()
        meta = context.attn_metadata
        if not meta:
            # Profiling pass has no pages yet. Still run both TP projections.
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))[0]
            return self.o_proj(q[:, : self.n * cfg.v_head_dim].contiguous())[0]
        m = meta[self.prefix]
        paged = len(self.kv_cache) == 3
        graph = getattr(context, "cudagraph_runtime_mode", None) == CUDAGraphMode.FULL
        if graph and not paged:
            raise RuntimeError("Full decode requires the paged OpenPangu backend")
        # During decode, never consult CPU length lists in the captured graph.
        if graph:
            count = len(x)
            batch = count // self.decode_width
            if batch * self.decode_width != count:
                raise ValueError("Incomplete uniform verification batch")
            offsets = None
        else:
            ends = m.actual_seq_lengths_q
            lengths = m.seq_lens_list
            count, batch = ends[-1], len(ends)
            offsets = m.query_start_loc[: batch + 1].int()
        pad = len(x) - count
        x = x[:count]
        positions = positions[:count]
        state_table = meta[self.mome.prefix][:batch]
        if self.checkpoint_all:
            # Read the preceding committed page and write every touched
            # column inside the kernel, including speculative crossings.
            if state_table.ndim != 2 or not paged:
                raise RuntimeError("OpenPangu all requires paged MLA and a live table")
            slots = state_table
        elif state_table.ndim == 2:
            slots = _mome_slots(
                state_table, positions, offsets, self.mome_block_size, self.decode_width
            )
        else:
            slots = state_table.int().contiguous()
        if graph:
            live = slots
            if self.checkpoint_all:
                live = _mome_slots(
                    slots, positions, None, self.mome_block_size, self.decode_width
                )
            pos = positions.view(batch, self.decode_width)
            positions = torch.where(live[:, None] > 0, pos, 0).reshape(-1)
            flags = (positions[:: self.decode_width] > 0).int()
        else:
            flags = (positions[offsets[:-1].long()] > 0).int()

        def conv(i, op, t):
            if self.checkpoint_all:
                return self.conv(
                    op,
                    t.contiguous(),
                    self.mome.kv_cache[i],
                    offsets,
                    slots,
                    flags,
                    positions=positions,
                    block_size=self.mome_block_size,
                )
            if self.decode_width > 1:
                return self.conv(
                    op,
                    t.contiguous(),
                    self.mome.kv_cache[i],
                    offsets,
                    slots,
                    flags,
                    positions=positions,
                )
            return self.conv(
                op, t.contiguous(), self.mome.kv_cache[i], offsets, slots, flags
            )

        d, r = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
        theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
        # Two-plane reference attention slices the raw phase for each chunk.
        # Only the paged backend can substitute its native rotary payload.
        phase, rotate = self.paged_mla.prepare_rotary(
            positions,
            theta,
            r,
            cfg.rope_interleave,
            self.max_model_len if paged else None,
        )
        q = self.q_a_layernorm(conv(0, self.qa_conv, self.q_a_proj(x)))
        qn, qr = self.q_b_proj(q)[0].view(-1, self.n, d + r).split((d, r), -1)
        qr = rotate(qr, phase, cfg.rope_interleave)
        kv, kr = self.kv_a_proj_with_mqa(x).split((cfg.kv_lora_rank, r), -1)
        kv = self.kv_a_layernorm(conv(1, self.compresskv_conv, kv))
        kr = rotate(kr.unsqueeze(1), phase, cfg.rope_interleave).squeeze(1)
        if paged:
            attended = self.paged_mla(
                self, m, x, positions, q, qn, qr, kv, kr, phase, graph
            )
            out = conv(2, self.o_conv, attended)
            return self.o_proj(F.pad(out, (0, 0, 0, pad)))[0]
        outputs = []
        begin = 0
        for i, end in enumerate(ends):
            # Bound scratch allocations for long DSA prefills.
            for left in range(begin, end, 64):
                s = slice(left, min(left + 64, end))
                outputs.append(
                    self._attention(
                        x[s],
                        q[s],
                        qn[s],
                        qr[s],
                        kv[s],
                        kr[s],
                        phase[s],
                        lengths[i] - end + left,
                        m.block_tables[i],
                    )
                )
            begin = end
        out = conv(2, self.o_conv, torch.cat(outputs))
        return self.o_proj(F.pad(out, (0, 0, 0, pad)))[0]


class OpenPanguBlockMHC(OpenPanguMHC, PluggableLayer):
    """Backend hook for block mixers only. Keep the final merge independent."""


class FlashBlock(nn.Module):
    def __init__(self, config, idx, prefix):
        super().__init__()
        cfg = config.model_config.hf_text_config
        h, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.attn_mhc_module = OpenPanguBlockMHC(cfg)
        self.mlp_mhc_module = OpenPanguBlockMHC(cfg)
        self.input_layernorm = RMSNorm(h, eps=eps)
        self.post_attention_layernorm = RMSNorm(h, eps=eps)
        self.pre_mlp_layernorm = RMSNorm(h, eps=eps)
        self.post_mlp_layernorm = RMSNorm(h, eps=eps)
        self.block_post_layernorm = (
            RMSNorm(h * cfg.mhc_num_stream, eps=eps)
            if idx in cfg.block_post_layernorm_idx
            else None
        )
        self.self_attn = FlashMLA(config, idx, prefix + ".self_attn")
        if idx < cfg.first_k_dense_replace:
            self.mlp = OpenPanguMLP(
                h,
                cfg.intermediate_size,
                cfg.hidden_act,
                config.quant_config,
                prefix=prefix + ".mlp",
            )
        else:
            self.mlp = OpenPanguMoE(
                cfg, config.parallel_config, config.quant_config, prefix + ".mlp"
            )

    def forward(self, streams, positions):
        x, post, mix = self.attn_mhc_module(streams)
        y = self.self_attn(self.input_layernorm(x), positions)
        streams = self.attn_mhc_module.expand(
            streams, self.post_attention_layernorm(y), post, mix
        )
        x, post, mix = self.mlp_mhc_module(streams)
        y = self.mlp(self.pre_mlp_layernorm(x))
        streams = self.mlp_mhc_module.expand(
            streams, self.post_mlp_layernorm(y), post, mix
        )
        if self.block_post_layernorm is not None:
            streams = self.block_post_layernorm(streams.flatten(1)).view_as(streams)
        return streams


class FlashBackbone(nn.Module):
    # Reuse the existing stacked MLP, EP expert and MTP filtering rules.
    _filter_spec_layers = OpenPanguModel._filter_spec_layers
    load_weights = OpenPanguModel.load_weights
    post_weight_load = OpenPanguModel.post_weight_load

    def __init__(self, config, prefix):
        super().__init__()
        self.config = cfg = config.model_config.hf_text_config
        self.embed_tokens = VocabParallelEmbedding(
            cfg.vocab_size, cfg.hidden_size, prefix=prefix + ".embed_tokens"
        )
        self.layers = nn.ModuleList(
            FlashBlock(config, i, f"{prefix}.layers.{i}")
            for i in range(cfg.num_hidden_layers)
        )
        self.merge_mhc_module = OpenPanguMHC(cfg, merge=True)
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, x, positions):
        streams = x.unsqueeze(1).expand(-1, self.config.mhc_num_stream, -1)
        for layer in self.layers:
            streams = layer(streams, positions)
        return self.norm(self.merge_mhc_module(streams))


class OpenPanguV2ForCausalLM(nn.Module, IsHybrid, MixtureOfExperts):
    supports_mamba_prefix_caching = True
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "experts": ["experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        cfg = vllm_config.model_config.hf_text_config
        self.config = cfg
        self.model = FlashBackbone(vllm_config, maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(
            cfg.vocab_size, cfg.hidden_size, prefix=maybe_prefix(prefix, "lm_head")
        )
        self.logits_processor = LogitsProcessor(cfg.vocab_size)
        experts = [
            layer.mlp
            for layer in self.model.layers
            if isinstance(layer.mlp, OpenPanguMoE)
        ]
        self.moe_layers = [m.experts for m in experts]
        self.num_moe_layers = len(experts)
        self.num_expert_groups = 1
        self.num_logical_experts = cfg.n_routed_experts
        self.num_physical_experts = experts[0].n_physical_experts
        self.num_local_physical_experts = experts[0].n_local_physical_experts
        self.num_redundant_experts = experts[0].n_redundant_experts
        self.n_routed_experts = cfg.n_routed_experts
        self.n_shared_experts = cfg.n_shared_experts

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return (vllm_config.model_config.dtype,) * 3

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return _state_shapes(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return (get_ring_copy_spec,) * 3

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        x = (
            inputs_embeds
            if inputs_embeds is not None
            else self.embed_input_ids(input_ids)
        )
        return self.model(x, positions)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(weights)
