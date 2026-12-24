# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash MTP: independent dense embeddings, sandwich norms and SWA per step."""

from copy import copy

import torch
from torch import nn

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.openpangu import OpenPanguModel, OpenPanguMoE
from vllm.model_executor.models.openpangu_v2 import FlashMLA, OpenPanguV2ForCausalLM
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix


class FlashPredictionLayer(nn.Module):
    def __init__(self, config, idx, prefix):
        super().__init__()
        cfg = config.model_config.hf_text_config
        h = cfg.hidden_size

        def norm():
            return RMSNorm(h, eps=cfg.rms_norm_eps)

        self.embed_tokens = VocabParallelEmbedding(
            cfg.vocab_size, h, prefix=prefix + ".embed_tokens"
        )
        self.enorm = norm()
        self.hnorm = norm()
        self.eh_proj = nn.Linear(h * 2, h, bias=False)
        self.input_layernorm = norm()
        self.post_attention_layernorm = norm()
        self.pre_mlp_layernorm = norm()
        self.post_mlp_layernorm = norm()
        self.self_attn = FlashMLA(config, idx, prefix + ".self_attn")
        self.mlp = OpenPanguMoE(cfg, config.parallel_config, None, prefix + ".mlp")
        self.shared_head = nn.Module()
        self.shared_head.norm = norm()
        self.shared_head.head = ParallelLMHead(
            cfg.vocab_size, h, prefix=prefix + ".shared_head.head"
        )

    def forward(self, embeds, positions, hidden):
        x = self.eh_proj(torch.cat((self.enorm(embeds), self.hnorm(hidden)), -1))
        y = self.self_attn(self.input_layernorm(x), positions)
        x = x + self.post_attention_layernorm(y)
        return x + self.post_mlp_layernorm(self.mlp(self.pre_mlp_layernorm(x)))


class FlashPredictor(nn.Module):
    load_weights = OpenPanguModel.load_weights
    post_weight_load = OpenPanguModel.post_weight_load

    def __init__(self, config, prefix):
        super().__init__()
        cfg = config.model_config.hf_text_config
        self.mtp_start_layer_idx = cfg.num_hidden_layers
        self.num_mtp_layers = cfg.num_nextn_predict_layers
        self.layers = nn.ModuleDict(
            {
                str(i): FlashPredictionLayer(config, i, f"{prefix}.layers.{i}")
                for i in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )

    def _filter_spec_layers(self, weights):
        for name, weight in weights:
            parts = name.split(".", 2)
            if len(parts) == 3 and parts[0] == "layers" and parts[1] in self.layers:
                yield name, weight

    def layer(self, step):
        if not 0 <= step < self.num_mtp_layers:
            raise ValueError(f"Missing OpenPangu prediction layer for step {step}")
        return self.layers[str(self.mtp_start_layer_idx + step)]


class OpenPanguV2MTP(nn.Module):
    packed_modules_mapping = OpenPanguV2ForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        # The ModelSlim export keeps predictor modules in their original
        # precision. Do not apply the main model's W4A8 policy to those MoEs.
        config = copy(vllm_config)
        config.quant_config = None
        self.config = config.model_config.hf_text_config
        self.model = FlashPredictor(config, maybe_prefix(prefix, "model"))
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def embed_input_ids(self, input_ids, spec_step_idx=0):
        return self.model.layer(spec_step_idx).embed_tokens(input_ids)

    def forward(
        self,
        input_ids,
        positions,
        hidden_states,
        inputs_embeds=None,
        spec_step_idx=0,
        intermediate_tensors=None,
    ):
        layer = self.model.layer(spec_step_idx)
        if inputs_embeds is None:
            inputs_embeds = layer.embed_tokens(input_ids)
        return layer(inputs_embeds, positions, hidden_states)

    def compute_logits(self, hidden_states, spec_step_idx=0):
        head = self.model.layer(spec_step_idx).shared_head
        return self.logits_processor(head.head, head.norm(hidden_states))

    def load_weights(self, weights):
        weights = ((name, w) for name, w in weights if name.startswith("model.layers."))
        return AutoWeightsLoader(self).load_weights(weights)
