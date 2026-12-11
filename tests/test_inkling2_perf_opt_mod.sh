#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MOD_DIR="$PROJECT_DIR/mods/inkling2-perf-opt"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

python3 - "$MOD_DIR" "$TMP_DIR" <<'PY'
import importlib.util
from pathlib import Path
import sys

mod_dir = Path(sys.argv[1])
root = Path(sys.argv[2])

spec = importlib.util.spec_from_file_location(
    "patch_inkling2_opt", mod_dir / "patch_inkling2_opt.py"
)
assert spec is not None and spec.loader is not None
patcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patcher)

# Create minimal syntactically valid fixture files containing every expected target hunk.
fixtures = {
    "models/inkling2/nvidia/moe.py": """class Inkling2Experts:
    def __init__(self):
        self.sm100 = use_sm100_kernels()
        self.sm120 = current_platform.is_device_capability_family(120)
        vllm_config = get_current_vllm_config_or_none()
        self.humming_nvfp4 = (
            self.sm120
            and self.nvfp4
            and vllm_config is not None
            and vllm_config.kernel_config.moe_backend == "humming"
        )

    def process_weights_after_loading(self) -> None:
        if self.sm100 or (self.sm120 and not self.humming_nvfp4):
            return
        weights = {}
        for name in ("w13", "w2"):
            amax, denominator = self.scales(name)
            global_scale = None
            if amax is not None and denominator is not None:
                global_scale = (
                    self.ones if self.humming_nvfp4 else amax.data / denominator.data
                )
            weights[name] = (
                getattr(self, f"{name}_weight").data,
                getattr(self, f"{name}_weight_scale").data,
                global_scale,
            )
        self.humming = (
            HummingNVFP4Experts(weights, self.shapes)
            if self.humming_nvfp4
            else HummingExperts(weights, self.shapes, self.nvfp4)
        )

    def _gemm(self, quantized, name: str, tiles, plan, projection: int):
        if self.humming_nvfp4:
            assert isinstance(self.humming, HummingNVFP4Experts)
            return self.humming.bmm(quantized, name, tiles, plan)
        return None

    def forward(self):
        if self.sm100 or self.sm120:
            src2dst, gammas, rows, tiles = routing
            gate_up = self._gemm(quantized, "w13", tiles, plan, 0)
            m = plan.max_ctas
            activated = swiglu_quantize(
                gate_up,
                gammas,
                self.gate_cap,
                self.up_cap,
                (rows, tiles[2 * m + 2 :], tiles[:m]),
                plan.tile,
                *self.scales("w2"),
            )
            del gate_up
            down = self._gemm(activated, "w2", tiles, plan, 1)

class Inkling2MoE:
    def forward(self):
        if not (experts.sm100 or experts.sm120):
            return None
""",
    "models/inkling2/nvidia/ops/moe_humming.py": """class HummingNVFP4Experts:
    def bmm(
        self,
        quantized: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        name: str,
        tiles: torch.Tensor,
        plan: ExpertPlan,
    ) -> torch.Tensor:
        ids = tiles
        rows = plan
        sorted_ids, expert_ids, count = moe_align_block_size(
            ids,
            self._block_m(name, rows),
            self.num_experts,
            ignore_invalid_experts=True,
        )[:3]
        return humming_forward(
            config,
            valid_shape_m=rows,
        )
""",
    "v1/worker/gpu/spec_decode/dflash/utils.py": """def load_dflash_model(target_model, vllm_config):
    dflash_model = None
    target_lm_head = None
    return dflash_model
""",
    "model_executor/models/qwen3_dflash.py": """class DFlashQwen3Model:
    def _project_context_kv_token_major(self, normed_context_states):
        if self._fused_kv_weight is not None:
            all_kv_flat = F.linear(
                normed_context_states, self._fused_kv_weight, self._fused_kv_bias
            )
            all_kv = all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
        return all_kv
""",
    "models/inkling2/nvidia/attention.py": """class Inkling2Attention:
    def process_weights_after_loading(self) -> None:
        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)

    def _project(self, x_q, x_k, x_v):
        weight = self.qkvr.weight
        if x_k is x_q and x_v is x_q:
            projected = linear(x_q, weight)
            add_linear_lora(self.qkvr, projected, x_q, range(6))
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        projected = linear(x_q, weight[: sum(self.q_side_splits)])
        k = linear(x_k, weight[q_side:k_end])
        v = linear(x_v, weight[k_end : k_end + kv_size])
        return projected, k, v

    def forward(self, output, out):
        out = linear(output, self.wo_ud.weight, out)
        return out
""",
    "models/inkling2/nvidia/model.py": """class Inkling2LogitsProcessor:
    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        if (
            self.head_dtype == torch.float32
            and isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            and use_sm12x_bf16_gemv(hidden_states, lm_head.weight, embedding_bias)
        ):
            return sm12x_bf16_gemv(
                hidden_states, lm_head.weight, embedding_bias, out_dtype=torch.float32
            )
        return None
""",
}

for rel, content in fixtures.items():
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)

# First apply must patch all files and install helper module.
patcher.apply(root, mod_dir)
helper_dst = root / "models/inkling2/nvidia/inkling2_humming_opt.py"
assert helper_dst.exists(), "Helper module was not installed"

# Second apply must be idempotent.
before = {rel: (root / rel).read_text() for rel in fixtures}
patcher.apply(root, mod_dir)
after = {rel: (root / rel).read_text() for rel in fixtures}
assert before == after, "Reapplying patch modified files"

# Fail closed when a source file does not match.
bad_root = root / "bad"
for rel, content in fixtures.items():
    p = bad_root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# mismatched\n" if rel.endswith("moe.py") else content)
try:
    patcher.apply(bad_root, mod_dir)
    raise AssertionError("Expected ValueError on mismatched source")
except ValueError:
    pass

# --- Runtime behavior checks (pure-Python mocks, no GPU/PyTorch required) ---
import os
import types

# 1. Verify moe_humming.py alignment cache & valid_rows forwarding.
moe_humming_ns = {
    "torch": types.SimpleNamespace(Tensor=object),
    "ExpertPlan": object,
    "config": None,
}
align_calls = []
forward_calls = []

def fake_align(ids, bm, num_experts, ignore_invalid_experts=True):
    align_calls.append((ids.data_ptr(), bm))
    return ("sorted", "experts", "count", "extra")

def fake_humming_forward(config, valid_shape_m=None):
    forward_calls.append(valid_shape_m)
    return ("out", valid_shape_m)

moe_humming_ns["moe_align_block_size"] = fake_align
moe_humming_ns["humming_forward"] = fake_humming_forward
exec((root / "models/inkling2/nvidia/ops/moe_humming.py").read_text(), moe_humming_ns)

class FakeTensor:
    def __init__(self, ptr, shape=(4, 4), val=1.0):
        self._ptr = ptr
        self.shape = shape
        self.val = val

    @property
    def data(self):
        return self

    @data.setter
    def data(self, other):
        self._ptr = other._ptr
        self.shape = other.shape
        self.val = other.val

    def data_ptr(self):
        return self._ptr

    def numel(self):
        return self.shape[0] * (self.shape[1] if len(self.shape) > 1 else 1) if self.shape else 0

    def new_empty(self, shape):
        return FakeTensor(self._ptr + 999, shape=shape)

    def split(self, sizes, dim=-1):
        return [FakeTensor(self._ptr + i) for i in range(len(sizes))]

    def to(self, dtype):
        return self

    def __add__(self, other):
        return FakeTensor(self._ptr, self.shape, self.val + other.val)

exp = moe_humming_ns["HummingNVFP4Experts"]()
exp.num_experts = 128
exp._block_m = lambda name, rows: 16

for k in (
    "INKLING2_OPT_MOE",
    "INKLING2_OPT_W4A4_TUNE",
    "INKLING2_OPT_MXFP8_MOE_TUNE",
    "INKLING2_OPT_DFLASH_LMHEAD",
    "INKLING2_OPT_DFLASH_BACKBONE",
    "INKLING2_OPT_TARGET_DENSE",
):
    os.environ.pop(k, None)

# Without INKLING2_OPT_* env vars, alignment cache is disabled.
ids_t = FakeTensor(1001)
exp.bmm((), "w13", ids_t, 8, valid_rows=64)
exp.bmm((), "w2", ids_t, 8, valid_rows=64)
assert len(align_calls) == 2, f"Expected 2 align calls without opt env, got {len(align_calls)}"
assert forward_calls == [64, 64], f"Expected valid_rows=64 forwarded, got {forward_calls}"
assert getattr(exp, "_last_align", None) is None

# With INKLING2_OPT_MOE set, w2 hits cache and clears _last_align.
align_calls.clear()
forward_calls.clear()
exp2 = moe_humming_ns["HummingNVFP4Experts"]()
exp2.num_experts = 128
exp2._block_m = lambda name, rows: 16
os.environ["INKLING2_OPT_MOE"] = "coda_nvfp4"
exp2.bmm((), "w13", ids_t, 8, valid_rows=128)
assert exp2._last_align is not None
exp2.bmm((), "w2", ids_t, 8, valid_rows=128)
assert len(align_calls) == 1, f"Expected 1 align call with cache, got {len(align_calls)}"
assert forward_calls == [128, 128], f"Expected valid_rows=128 forwarded, got {forward_calls}"
assert exp2._last_align is None, "_last_align should be cleared after w2"

# 2. Verify attention.py preserves add_linear_lora on both fused and split paths.
lora_calls = []
attn_ns = {
    "add_linear_lora": lambda mod, out, x, idx: lora_calls.append(tuple(idx)),
    "linear": lambda x, w, out=None: x,
}
exec((root / "models/inkling2/nvidia/attention.py").read_text(), attn_ns)
attn = attn_ns["Inkling2Attention"]()
attn.qkvr = object()
attn.split_sizes = [1, 1, 1, 1, 1, 1]
attn.q_side_splits = [1, 1, 1, 1]
attn._humming_qkvr_full = lambda x: x
attn._humming_q_side = lambda x: x
attn._humming_k = lambda x: x
attn._humming_v = lambda x: x
x0, x1, x2 = FakeTensor(1), FakeTensor(2), FakeTensor(3)
attn._project(x0, x0, x0)
assert lora_calls == [(0, 1, 2, 3, 4, 5)], f"Unexpected fused lora calls: {lora_calls}"
lora_calls.clear()
attn._project(x0, x1, x2)
assert lora_calls == [(0, 1, 2, 3), (4,), (5,)], f"Unexpected split lora calls: {lora_calls}"

# 3. Verify inkling2_humming_opt.py TP=1 guard & target lm_head pre-quant + untied/tied freeing.
fake_torch = types.ModuleType("torch")
fake_torch.Tensor = FakeTensor
fake_torch.device = str
fake_torch.nn = types.SimpleNamespace(Module=type("Module", (), {"__init__": lambda self: None}))
fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
fake_torch.float32 = "float32"
fake_vllm = types.ModuleType("vllm")
fake_vllm_me = types.ModuleType("vllm.model_executor")
fake_vllm_mel = types.ModuleType("vllm.model_executor.layers")
fake_vllm_linear = types.ModuleType("vllm.model_executor.layers.linear")
fake_vllm_linear.LinearMethodBase = type("LinearMethodBase", (), {})
sys.modules["torch"] = fake_torch
sys.modules["vllm"] = fake_vllm
sys.modules["vllm.model_executor"] = fake_vllm_me
sys.modules["vllm.model_executor.layers"] = fake_vllm_mel
sys.modules["vllm.model_executor.layers.linear"] = fake_vllm_linear

opt_spec = importlib.util.spec_from_file_location("inkling2_humming_opt", helper_dst)
opt_mod = importlib.util.module_from_spec(opt_spec)
opt_spec.loader.exec_module(opt_mod)

# TP > 1 must fail closed in HummingDraftLMHead
try:
    opt_mod.HummingDraftLMHead(types.SimpleNamespace(tp_size=2, weight=FakeTensor(10)), 100, "nvfp4")
    raise AssertionError("Expected ValueError for tp_size != 1")
except ValueError:
    pass

# Stub HummingDenseOp for CPU-only test of quantize_dflash_model_inplace & _apply_head
class StubDenseOp:
    def __init__(self, weight, mode, bias=None, **kwargs):
        self.mode = mode
        self.tensors = {"bias": bias} if bias is not None else {}

    def __call__(self, x):
        b = self.tensors.get("bias")
        return x + b if b is not None else x

opt_mod.HummingDenseOp = StubDenseOp

os.environ["INKLING2_OPT_TARGET_DENSE"] = "nvfp4_all"
os.environ.pop("INKLING2_OPT_DFLASH_LMHEAD", None)
os.environ.pop("INKLING2_OPT_DFLASH_BACKBONE", None)

# Untied target lm_head weight should be freed
untied_head = types.SimpleNamespace(weight=FakeTensor(200, (16, 16)), bias=None)
dflash_untied = types.SimpleNamespace(
    model=types.SimpleNamespace(embed_tokens=types.SimpleNamespace(weight=FakeTensor(100, (16, 16))))
)
opt_mod.quantize_dflash_model_inplace(dflash_untied, untied_head)
assert hasattr(untied_head, "_humming_target_lmhead_op")
assert untied_head.weight.shape == (0,), "Expected untied target lm_head weight to be freed"

# Tied target lm_head weight must NOT be freed
shared_w = FakeTensor(300, (16, 16))
tied_head = types.SimpleNamespace(weight=shared_w, bias=None)
dflash_tied = types.SimpleNamespace(
    model=types.SimpleNamespace(embed_tokens=types.SimpleNamespace(weight=shared_w))
)
opt_mod.quantize_dflash_model_inplace(dflash_tied, tied_head)
assert hasattr(tied_head, "_humming_target_lmhead_op")
assert tied_head.weight.shape == (16, 16), "Tied target lm_head weight must not be freed"

# 4. Verify model.py _apply_head applies embedding_bias even when op was pre-built without bias.
pkg_name = "fake_nvidia_pkg"
pkg_mod = types.ModuleType(pkg_name)
pkg_mod.__path__ = []
sys.modules[pkg_name] = pkg_mod
sys.modules[f"{pkg_name}.inkling2_humming_opt"] = opt_mod
model_ns = {"__package__": pkg_name, "torch": fake_torch}
exec((root / "models/inkling2/nvidia/model.py").read_text(), model_ns)
lp = model_ns["Inkling2LogitsProcessor"]()
lp.head_dtype = "float32"
res = lp._apply_head(untied_head, FakeTensor(1, val=2.0), FakeTensor(2, val=5.0))
assert res.val == 7.0, f"Expected embedding_bias to be added (7.0), got {res.val}"
assert lp._humming_head_mode == "nvfp4"

# 5. Verify GB10 Humming kernel tuning tables (W4A4 MoE, MXFP8 MoE, and dense NVFP4/MXFP8).
os.environ["INKLING2_OPT_W4A4_TUNE"] = "1"
os.environ["INKLING2_OPT_MXFP8_MOE_TUNE"] = "1"
w4a4_mock = types.SimpleNamespace(
    tunings={"w13": [[0, 4, {"use_stream_k": True}]], "w2": [[0, 4, {"use_stream_k": True}]]},
    tuning_strs={},
)
opt_mod.tune_humming_experts_gb10(w4a4_mock, nvfp4=True, is_w4a4=True)
assert len(w4a4_mock.tunings["w13"]) == 7 and len(w4a4_mock.tunings["w2"]) == 7
assert w4a4_mock.tunings["w13"][1][2]["block_shape"] == [32, 256, 128]
assert w4a4_mock.tunings["w2"][1][2]["num_ctas_per_sm"] == 3

mxfp8_mock = types.SimpleNamespace(
    tunings={"w13": [[0, 2, {"use_stream_k": True}]], "w2": [[0, 2, {"use_stream_k": True}]]},
    tuning_strs={},
)
opt_mod.tune_humming_experts_gb10(mxfp8_mock, nvfp4=False, is_w4a4=False)
assert len(mxfp8_mock.tunings["w13"]) == 6 and len(mxfp8_mock.tunings["w2"]) == 6
assert mxfp8_mock.tunings["w13"][1][2]["block_shape"] == [16, 256, 64]

dense_nvfp4_head = [[1, 8, {}], [9, 16, {}], [17, 32, {}], [33, 64, {}]]
opt_mod._tune_dense_gb10(dense_nvfp4_head, mode="nvfp4", pad_n=200192, pad_k=2304)
assert dense_nvfp4_head[1][2]["block_shape"] == [16, 256, 128]
assert dense_nvfp4_head[1][2]["use_tma"] is False

dense_mxfp8_bb = [[1, 8, {}], [9, 16, {}]]
opt_mod._tune_dense_gb10(dense_mxfp8_bb, mode="mxfp8", pad_n=13824, pad_k=2304)
assert dense_mxfp8_bb[0][2]["block_shape"] == [8, 256, 32]
assert dense_mxfp8_bb[0][2]["use_tma"] is True
PY

echo "[PASS] inkling2-perf-opt mod applies cleanly, is idempotent, fails closed, and passes runtime checks"
