"""Summarize a CUDA trace of one streaming request on the pinned NVFP4 DFlash2 profile."""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path


def union_us(intervals):
    """Return elapsed time covered by at least one kernel, including overlapping streams once."""
    end = float("-inf")
    total = 0.0
    for a, b in sorted(intervals):
        total += max(0, b - max(end, a))
        end = max(end, b)
    return total


def group(name):
    """Identify Humming projections by the pinned model's N and K dimensions."""
    shape = re.search(r"Shape<0u, (\d+)u, (\d+)u>", name)
    if name.startswith("void humming<") and shape:
        n, k = map(int, shape.groups())
        if n == 2304 and k in (2304, 1152):
            activation = name.partition("FloatingPointType<")[2]
            if activation.startswith("4u,"):
                kind = "expert W4A4"
            elif activation.startswith("16u,"):
                kind = "coda W4A16"
            else:
                raise ValueError("Unexpected MoE activation type")
            return kind + (" w13" if k == 2304 else " w2")
        if n == 200192:
            return "draft head"
        if n == 201216:
            return "target head"
        if n in (1024, 6656, 8704) or k == 3072:
            return "target dense"
        if n in (6144, 10240, 13824) or k in (4096, 6912, 9216):
            return "draft dense"
    if name == "_situ_quantize_kernel":
        return "SiTU"
    if name.startswith("_rel_"):
        return "attention"
    if "moe_align_block_size_kernel" in name:
        return "alignment"
    return "other"


def summarize(trace):
    kernels = [e for e in trace["traceEvents"] if e.get("cat") == "kernel"]
    if not kernels:
        raise ValueError("No GPU kernels found")
    events = [(e["ts"], e["ts"] + e["dur"], group(e["name"])) for e in kernels]
    counts = Counter(c for _, _, c in events)
    steps = counts["target head"]
    if not steps or counts["draft head"] != steps:
        raise ValueError("Expected one target and draft head per verification step")

    def covered(*classes):
        return union_us((a, b) for a, b, c in events if not classes or c in classes)

    def ms(duration):
        return round(duration / (1000 * steps), 4)

    span = max(b for _, b, _ in events) - min(a for a, _, _ in events)
    experts = ["expert W4A4 w13", "expert W4A4 w2", "coda W4A16 w13", "coda W4A16 w2"]
    return {
        "kernel_count": len(events),
        "steps": steps,
        "span_ms_per_step": ms(span),
        "busy_ms_per_step": ms(covered()),
        "groups": {
            name: {"count": count, "ms_per_step": ms(covered(name))}
            for name, count in counts.most_common()
        },
        "all_experts_ms": ms(covered(*experts)),
        "situ_outside_experts_ms": ms(covered("SiTU", *experts) - covered(*experts)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    path = parser.parse_args().trace
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as source:
        print(json.dumps(summarize(json.load(source)), indent=2))
