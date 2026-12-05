#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MOD_DIR="$PROJECT_DIR/mods/inkling2-dflash2"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

python3 - "$MOD_DIR" "$TMP_DIR" <<'PY'
import importlib.util
from pathlib import Path
import sys

mod_dir = Path(sys.argv[1])
root = Path(sys.argv[2])

spec = importlib.util.spec_from_file_location(
    "patch_inkling_dflash2", mod_dir / "patch_inkling_dflash2.py"
)
assert spec is not None and spec.loader is not None
patcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patcher)

fixtures = {
    "v1/worker/gpu/spec_decode/eagle/eagle3_utils.py": """def get_layers(spec_config, dflash_config):
    if True:
        if True:
            # Add 1 to convert DFlash's aux layer id semantics
            return ()
""",
    "model_executor/models/qwen3_dflash2.py": """class Selector:
    def __init__(self, top_k):
        self.top_k = top_k
        self.predecessor_codebook = None

    def score(self, hidden_states):
        hidden = self.hidden_projection(hidden_states)
        return _score_edges(
            hidden,
            self.top_k,
        )


class DFlash2Qwen3Model:
    def __init__(self, vllm_config):
        draft_config = self.config.dflash_config
        self.input_embedding_scale = float(1.0)
        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)
        # Candidates index the selector codebooks, which have the draft's
        # vocabulary; the target's vocabulary can be larger.
        self.candidate_logits_processor = LogitsProcessor(
            min(vllm_config.model_config.get_vocab_size(), self.config.vocab_size),
        )

    def embed_input_ids(self, input_ids):
        return super().embed_input_ids(input_ids) * self.input_embedding_scale
""",
    "v1/worker/gpu/spec_decode/dflash/utils.py": """def load_dflash_model(dflash_model, draft_inner, target_inner, vllm_config):
    maybe_share_target_embed(dflash_model, draft_inner, target_inner)
    return dflash_model
""",
}

for rel, content in fixtures.items():
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)

# First apply must patch all files.
patcher.apply(root)

# Second apply must be idempotent.
before = {rel: (root / rel).read_text() for rel in fixtures}
patcher.apply(root)
after = {rel: (root / rel).read_text() for rel in fixtures}
assert before == after, "Reapplying patch modified files"

# Fail closed when a source file does not match.
bad_root = root / "bad"
for rel, content in fixtures.items():
    p = bad_root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# mismatched\n" if rel.endswith("eagle3_utils.py") else content)
try:
    patcher.apply(bad_root)
    raise AssertionError("Expected ValueError on mismatched source")
except ValueError:
    pass
PY

echo "[PASS] inkling2-dflash2 mod applies cleanly, is idempotent, and fails closed"
