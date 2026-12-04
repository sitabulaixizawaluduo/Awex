# Licensed to the Awex developers under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Explicit Qwen4-MoE (``Qwen/Qwen4-35B-A3B``) AWEX mappings.

Qwen4-MoE shares the exact hybrid GDN + QSA + hyper-connection + PLE + MoE
weight layout with Qwen4-Exp while using the ``Qwen4MoeForConditionalGeneration``
HuggingFace architecture identifier.

Like ``awex.models.qwen4_exp``, these factories do not self-register via
module-level ``CONFIG``: PLE table and visual residency require explicit
frozen-contract binding via :func:`register_qwen4_moe_awex`.
"""

from __future__ import annotations

from collections.abc import Callable

from awex.models.qwen4_exp import (
    build_mcore_converter,
    build_sglang_converter,
    build_sharding_strategy,
)

QWEN4_MOE_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"

__all__ = [
    "QWEN4_MOE_ARCHITECTURE",
    "build_mcore_converter",
    "build_sharding_strategy",
    "build_sglang_converter",
    "register_qwen4_moe_awex",
]


def register_qwen4_moe_awex(
    *,
    mcore_binder: Callable[[object], None] | None = None,
    sglang_binder: Callable[[object], None] | None = None,
) -> None:
    """Register Qwen4-MoE factories after AWEX has built its model registry.

    Optional process-local, hashable binders run on every native construction,
    including metadata resolvers and payload converters. Reuse the same
    callback when registering again; call ``refresh_frozen_contract`` before
    each transfer and after model recovery. Refuse to overwrite an unrelated
    adapter registered under ``Qwen4MoeForConditionalGeneration``.
    """
    from awex.models.registry import ModelRegistry

    entry = {
        "model_name": QWEN4_MOE_ARCHITECTURE,
        "mcore_converter": build_mcore_converter
        if mcore_binder is None
        else build_mcore_converter(mcore_binder),
        "sglang_converter": build_sglang_converter
        if sglang_binder is None
        else build_sglang_converter(sglang_binder),
        "sharding_strategy": build_sharding_strategy(),
    }
    existing = ModelRegistry.models.get(QWEN4_MOE_ARCHITECTURE)
    if existing is not None and existing != entry:
        raise ValueError("A different Qwen4Moe AWEX adapter is already registered")
    ModelRegistry.models[QWEN4_MOE_ARCHITECTURE] = entry
