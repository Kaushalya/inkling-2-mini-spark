#!/usr/bin/env bash
set -euo pipefail
mod_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$mod_dir/patch_inkling_dflash2.py"
