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

import pytest
import torch

from awex.models import qwen4_moe
from awex.models.qwen4_exp_layout import Qwen4ExpGDNLayout, pack_qwen4_exp_gated_qkv
from awex.models.registry import ModelRegistry
from awex.sharding.param_sharding import ShardingType


def test_register_qwen4_moe_awex_registers_without_affecting_qwen4_exp(monkeypatch):
    models = {}
    monkeypatch.setattr(ModelRegistry, "models", models)

    qwen4_moe.register_qwen4_moe_awex()

    assert qwen4_moe.QWEN4_MOE_ARCHITECTURE in models
    assert "Qwen4ExpForConditionalGeneration" not in models
    entry = models[qwen4_moe.QWEN4_MOE_ARCHITECTURE]
    assert entry["model_name"] == "Qwen4MoeForConditionalGeneration"
    assert entry["mcore_converter"] is qwen4_moe.build_mcore_converter
    assert entry["sglang_converter"] is qwen4_moe.build_sglang_converter
    assert entry["sharding_strategy"] is qwen4_moe.build_sharding_strategy()


def test_register_qwen4_moe_awex_is_idempotent_and_rejects_conflict(monkeypatch):
    models = {}
    monkeypatch.setattr(ModelRegistry, "models", models)

    def binder_a(_converter):
        return None

    def binder_b(_converter):
        return None

    qwen4_moe.register_qwen4_moe_awex(mcore_binder=binder_a)
    qwen4_moe.register_qwen4_moe_awex(mcore_binder=binder_a)

    with pytest.raises(ValueError, match="different Qwen4Moe AWEX adapter"):
        qwen4_moe.register_qwen4_moe_awex(mcore_binder=binder_b)


def test_qwen4_moe_sharding_strategy_handles_replicated_and_rejects_uncontracted_ple():
    strategy_cls = qwen4_moe.build_sharding_strategy()
    strategy = strategy_cls.__new__(strategy_cls)

    for replicated_name in (
        "model.hyper_connection_mixer.hc_norm.weight",
        "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.layers.2.ple.conv1d.weight",
    ):
        assert strategy.get_sharding_strategy(replicated_name) == (
            ShardingType.NO_SHARDING,
            0,
            1,
        )

    with pytest.raises(NotImplementedError, match="explicit table/buffer contract"):
        strategy.get_sharding_strategy(
            "model.layers.2.ple.ple_embedding.ngram_embedding.weight"
        )


@pytest.mark.parametrize("train_tp", [1, 2, 4])
@pytest.mark.parametrize("infer_tp", [1, 2, 4])
def test_qwen4_35b_a3b_gdn_and_gated_qkv_geometry(train_tp, infer_tp):
    """Verify Qwen/Qwen4-35B-A3B head dimensions (16 key / 32 value GDN, 16 Q / 2 KV QSA)."""
    layout = Qwen4ExpGDNLayout(
        num_key_heads=16,
        num_value_heads=32,
        key_head_dim=128,
        value_head_dim=128,
    )
    # Per key-head widths: q=128, k=128, v=2*128=256, z=2*128=256, b=2, a=2 -> 772 rows/head
    gdn_input = torch.randn(16 * 772, 4)
    qkvz, ba = layout.pack_input(gdn_input, train_tp, infer_tp)
    assert qkvz.shape == (16 * (128 + 128 + 256 + 256), 4)
    assert ba.shape == (16 * 4, 4)

    # Full attention: 16 Q heads (x2 for gate), 2 KV heads, head_dim=256 -> (32 + 2 + 2) * 256
    qkv = torch.randn((16 * 2 + 2 + 2) * 256, 4)
    packed = pack_qwen4_exp_gated_qkv(qkv, 16, 2, 256, infer_tp)
    expected_kv_copies = max(infer_tp, 2)
    assert packed.shape == ((16 * 2 + 2 * expected_kv_copies) * 256, 4)
