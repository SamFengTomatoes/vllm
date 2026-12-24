# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import PretrainedConfig


class OpenPanguV2Config(PretrainedConfig):
    """OpenPangu 2.0 stores main and MTP windows in the same layer table."""

    model_type = "openpangu_v2"

    def __init__(
        self,
        num_hidden_layers: int = 0,
        num_nextn_predict_layers: int = 0,
        dsa_layers: list[int] | None = None,
        swa_layers: list[int] | None = None,
        sliding_window_list: list[int] | None = None,
        sliding_window: int | None = None,
        **kwargs,
    ):
        self.num_hidden_layers = num_hidden_layers
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.dsa_layers = dsa_layers or []
        self.swa_layers = swa_layers or []
        if sliding_window_list is None:
            sliding_window_list = (
                [sliding_window] * len(self.swa_layers) if sliding_window else []
            )
        if len(sliding_window_list) != len(self.swa_layers) or any(
            w <= 0 for w in sliding_window_list
        ):
            raise ValueError("Expected one positive window per SWA layer")
        self.sliding_window_list = sliding_window_list
        self.sliding_window = sliding_window
        ids = self.dsa_layers + self.swa_layers
        total = num_hidden_layers + num_nextn_predict_layers
        if len(set(ids)) != len(ids) or any(i < 0 or i >= total for i in ids):
            raise ValueError("Invalid or duplicate OpenPangu attention layer index")
        if not set(range(num_hidden_layers)).issubset(ids):
            raise ValueError("Every main layer must specify DSA or SWA")
        layer_types = [
            "sliding_attention" if i in self.swa_layers else "full_attention"
            for i in range(num_hidden_layers)
        ]
        if kwargs.pop("layer_types", None) not in (None, layer_types):
            raise ValueError("layer_types disagrees with the OpenPangu layer table")
        self.layer_types = layer_types
        super().__init__(**kwargs)

    def window_for_layer(self, layer_idx: int) -> int | None:
        if layer_idx in self.dsa_layers:
            return None
        return self.sliding_window_list[self.swa_layers.index(layer_idx)]
