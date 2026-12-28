# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Adapt Qwen3 Q/K projections and connect HP attention to the vLLM cache."""

from __future__ import annotations

from types import MethodType
from typing import Any

import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from hyper_parallel.components.checkpoint.load_groups import local_target_tensor
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_rl.unified_execution.models import get_model_family
from hyper_rl.unified_execution.models.structure import validate_gqa_execution_path
from hyper_rl.unified_execution.vllm.parallel_context import payload_from_vllm_config

_ATTENTION_INTERFACE = "hyper_parallel_vllm"


def bind_qk_norm_rope(attention: GroupedQueryAttentionModule, norm_forwards: tuple) -> None:
    """Fuse the ordinary grouped projection after HP has sharded its parameters."""
    # Subclasses and hooked norms must retain their own projection semantics.
    # pylint: disable=unidiomatic-typecheck,protected-access
    if (type(attention) is GroupedQueryAttentionModule and attention.fuse_qkv
            and attention.qk_head_dim == attention.v_head_dim == 128
            and not attention.rotary_interleaved
            and all(getattr(type(norm), "forward", None) in norm_forwards and "forward" not in vars(norm)
                    and type(norm).__call__ is torch.nn.Module.__call__
                    and not norm._forward_hooks and not norm._forward_pre_hooks
                    for norm in (attention.q_norm, attention.k_norm))
            and attention.q_norm.variance_epsilon == attention.k_norm.variance_epsilon):
        attention.project_qkv = MethodType(project_qkv_with_fused_rope, attention)


def project_qkv_with_fused_rope(self, hidden_states, positions):
    """Return HP's local BSND query, key, value and optional output state."""
    if (hidden_states.device.type == "cpu" or torch.is_grad_enabled() or (self.training and self.attention_dropout)
            or hidden_states.ndim != 3 or hidden_states.shape[0] != 1
            or hidden_states.dtype != torch.bfloat16
            or self.q_norm.weight.dtype != torch.bfloat16 or self.k_norm.weight.dtype != torch.bfloat16
            or positions is None
            or any(x.dtype != torch.bfloat16 or x.shape != (*hidden_states.shape[:2], 128)
                   for x in positions)):
        return GroupedQueryAttentionModule.project_qkv(self, hidden_states, positions)

    # Triton is needed only when an accelerator executes the fused layout.
    from hyper_rl.unified_execution.ops.attention.qk_norm_rope import qk_norm_rope  # pylint: disable=C0415

    batch, rows, _ = hidden_states.shape
    packed = self.linear_qkv(hidden_states).flatten(0, 1)
    groups = self.num_key_value_heads
    cos, sin = positions
    query, key = qk_norm_rope(packed.contiguous(), local_target_tensor(self.q_norm.weight),
                              local_target_tensor(self.k_norm.weight), cos.reshape(rows, 128).contiguous(),
                              sin.reshape(rows, 128).contiguous(), groups, self.q_norm.variance_epsilon)
    value = packed.view(batch, rows, groups, self.qkv_group_width)[..., -self.v_head_dim:]
    return query.unsqueeze(0), key.unsqueeze(0), value, None


def paged_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Convert HP/HF BNSD tensors to vLLM's scheduled token layout.

    Request boundaries, absolute cache slots and dummy forwards are owned by
    the current vLLM forward context. No HF cache or mask may be supplied.

    Q is [1, Nq, L, D]; K/V are [1, Nkv, L, D], after HP projections and RoPE.
    The bridge removes HP SP alignment rows, passes [T, N*D] to vLLM, then
    restores [1, L, Nq, D]. T is the native scheduled row count; request and
    PCP padding remain owned by vLLM's metadata rather than inferred from Q.
    """
    del kwargs, scaling
    if attention_mask is not None or dropout != 0.0:
        raise ValueError("Unified vLLM attention requires no HF mask and zero dropout")
    if any(tensor.ndim != 4 or tensor.shape[0] != 1 for tensor in (query, key, value)):
        raise ValueError("Unified vLLM attention expects one flattened token batch in BNSD layout")
    core = module.vllm_attention
    num_tokens = query.shape[2]
    scheduled = getattr(module, "unified_token_count", num_tokens)
    flattened = [tensor.transpose(1, 2).reshape(num_tokens, tensor.shape[1] * tensor.shape[3])[:scheduled]
                 for tensor in (query, key, value)]
    output = core(*flattened)
    multiple = getattr(module, "unified_sp_multiple", 1)
    if multiple > 1:
        # The same compiled segment must restore both zero and nonzero SP padding.
        output = torch.cat((output, output.new_zeros((multiple - 1, output.shape[-1]))))[:num_tokens]
    output = output.reshape(1, num_tokens, query.shape[1], value.shape[-1])
    return output, None


def install_paged_attention(model: nn.Module, vllm_config: Any, prefix: str = "") -> None:
    """Replace only the core attention interface on each original decoder."""
    # vLLM is optional in training processes and CPU-only tooling.
    from vllm.model_executor.layers.attention import Attention  # pylint: disable=C0415

    payload = payload_from_vllm_config(vllm_config)
    backend_name = payload.get("attention_backend", "native")
    if backend_name not in ("native", "flash_attention_npu_v4"):
        raise ValueError(f"Unknown unified attention backend: {backend_name}")
    backend_options = {}
    family = get_model_family(model.config.model_type)
    attentions = [getattr(layer, family.attention_attribute) for layer in model.layers]
    if backend_name == "flash_attention_npu_v4":
        # Ascend and V4 remain optional for the native mode and training imports.
        from hyper_rl.unified_execution.vllm.backend_v4 import (  # pylint: disable=C0415
            UnifiedAscendAttentionBackend,
        )

        backend_options["attn_backend"] = UnifiedAscendAttentionBackend
        _, attentions = validate_gqa_execution_path(model)
    ALL_ATTENTION_FUNCTIONS.register(_ATTENTION_INTERFACE, paged_attention_forward)
    for index, attention in enumerate(attentions):
        config = attention.config
        head_size = getattr(attention, "qk_head_dim", getattr(config, "head_dim", None))
        head_size = head_size or config.hidden_size // config.num_attention_heads
        tp_size = getattr(model, "inference_tp_size", 1)
        if config.num_attention_heads % tp_size or config.num_key_value_heads % tp_size:
            raise ValueError("HP Qwen3 paged attention requires query and KV head counts divisible by TP")
        layer_prefix = f"{prefix}." if prefix else ""
        attention.vllm_attention = Attention(
            num_heads=config.num_attention_heads // tp_size,
            head_size=head_size,
            scale=attention.scaling,
            num_kv_heads=config.num_key_value_heads // tp_size,
            cache_config=vllm_config.cache_config,
            quant_config=None,
            per_layer_sliding_window=getattr(attention, "sliding_window", None),
            prefix=f"{layer_prefix}model.layers.{index}.self_attn.vllm_attention",
            **backend_options,
        )
        if hasattr(attention, "attention_interface"):
            attention.attention_interface = paged_attention_forward
        attention.config._attn_implementation = _ATTENTION_INTERFACE  # pylint: disable=protected-access
    # This is the independent inference config; training retains its own backend.
    model.config._attn_implementation = _ATTENTION_INTERFACE  # pylint: disable=protected-access
