#!/usr/bin/env python3
"""Render the historical and December GB10 benchmarks with Pillow."""

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def historical_results():
    """Use the published summary. No individual November runs were committed."""
    source = DOCS / "inkling-2-mini-optimization-benchmarks.md"
    section = source.read_text().split("## 8.", 1)[1].split("#### Sample Variance", 1)[0]
    profiles = {
        "dflash2": "Baseline",
        "tuned": "Tuned MoE",
        "mxfp8": "Tuned MXFP8",
        "nvfp4": "Tuned NVFP4",
    }
    rows = []
    for profile, label in profiles.items():
        (line,) = (
            line for line in section.splitlines() if line.startswith("| ") and f"`{profile}`" in line
        )
        pairs = re.findall(r"([0-9.,]+) ± ([0-9.]+)", line)
        if len(pairs) != 8:
            raise ValueError(f"Expected 8 metrics in {profile} row")
        keys = ("coding", "step", "sampled", "c4", "c8", "prefill", "dec41k", "long_step")
        row = {key: (float(mean.replace(",", "")), float(ci)) for key, (mean, ci) in zip(keys, pairs)}
        row.update(label=label, sublabel=f"{profile} profile", primary=profile in ("dflash2", "tuned"))
        if profile == "tuned":
            row["deltas"] = ("coding", "sampled", "dec41k")
        if profile == "nvfp4":
            row["deltas"] = keys
        rows.append(row)
    return rows


DOCS = Path(__file__).resolve().parents[1] / "docs"
ARCHIVE = DOCS / "results" / "2026-12-12-gb10.json.gz"


@dataclass(frozen=True)
class Panel:
    title: str
    maximum: int
    tick: int
    series: list[tuple[str, str, tuple[int, int, int]]]
    digits: int = 1
    percent_digits: int = 0


# Palette (high contrast on clean light canvas, colorblind-friendly)
BG = (255, 255, 255)
PANEL_BG = (248, 250, 252)
PANEL_BORDER = (226, 232, 240)
GRID = (226, 232, 240)
TEXT_DARK = (15, 23, 42)
TEXT_MUTED = (71, 85, 105)
TEXT_SUBTLE = (100, 116, 139)
ERR_BAR = (15, 23, 42)

# Native weights vs. Quantized badge & card accents
NATIVE_BG = (236, 253, 245)  # Emerald 50
NATIVE_BORDER = (110, 231, 183)  # Emerald 300
NATIVE_TEXT = (6, 95, 70)  # Emerald 800
NATIVE_ACCENT = (16, 185, 129)  # Emerald 500

QUANT_BG = (245, 243, 255)  # Violet 50
QUANT_BORDER = (196, 181, 253)  # Violet 300
QUANT_TEXT = (91, 33, 182)  # Violet 800
QUANT_ACCENT = (124, 58, 237)  # Violet 600

DIVIDER_COLOR = (148, 163, 184)  # Slate 400

COL_CODING = (37, 99, 235)  # Blue 600
COL_SAMPLED = (16, 185, 129)  # Emerald 500
COL_DEC41K = (245, 158, 11)  # Amber 500

COL_C4 = (99, 102, 241)  # Indigo 500
COL_C8 = (15, 118, 110)  # Teal 700


def load_font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_rounded_bar(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: tuple[int, int, int],
    radius: int,
) -> None:
    if x1 <= x0:
        return
    r = min(radius, int((y1 - y0) / 2), int((x1 - x0) / 2))
    draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=color)
    if x1 - x0 > r:
        draw.rectangle([x0, y0, x0 + r, y1], fill=color)


def draw_ci_whisker(
    draw: ImageDraw.ImageDraw,
    x_lo: float,
    x_hi: float,
    y_mid: float,
    cap_half: float,
    scale: int,
) -> None:
    # Subtle white halo behind dark whisker for legibility over bar fill
    w_halo = 4 * scale
    w_line = 2 * scale
    draw.line([(x_lo, y_mid), (x_hi, y_mid)], fill=(255, 255, 255), width=w_halo)
    draw.line([(x_lo, y_mid - cap_half), (x_lo, y_mid + cap_half)], fill=(255, 255, 255), width=w_halo)
    draw.line([(x_hi, y_mid - cap_half), (x_hi, y_mid + cap_half)], fill=(255, 255, 255), width=w_halo)
    draw.line([(x_lo, y_mid), (x_hi, y_mid)], fill=ERR_BAR, width=w_line)
    draw.line([(x_lo, y_mid - cap_half), (x_lo, y_mid + cap_half)], fill=ERR_BAR, width=w_line)
    draw.line([(x_hi, y_mid - cap_half), (x_hi, y_mid + cap_half)], fill=ERR_BAR, width=w_line)


def draw_dashed_hline(
    draw: ImageDraw.ImageDraw,
    x0: float,
    x1: float,
    y: float,
    color: tuple[int, int, int],
    width: int,
    dash: int,
    gap: int,
) -> None:
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x + dash, x1), y)], fill=color, width=width)
        x += dash + gap


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    bg: tuple[int, int, int],
    border: tuple[int, int, int],
    fg: tuple[int, int, int],
    font: ImageFont.FreeTypeFont,
    scale: int,
) -> float:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x = 7 * scale
    pad_y = 3 * scale
    w = tw + 2 * pad_x
    h = th + 2 * pad_y
    draw.rounded_rectangle(
        [x, y, x + w, y + h],
        radius=h // 2,
        fill=bg,
        outline=border,
        width=1 * scale,
    )
    draw.text((x + pad_x, y + pad_y - 1 * scale), text, fill=fg, font=font)
    return w


def render_chart(out_path: Path, *, title, subtitle, key, badges, rows, panels, footer, divider=None):
    """Render aligned rows. Each series value is (estimate, CI half-width) or absent."""
    height = 640 + (len(rows) - 4) * 92
    scale = 2
    W, H = 1520 * scale, height * scale
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(True, 26 * scale)
    f_subtitle = load_font(False, 14 * scale)
    f_panel = load_font(True, 16 * scale)
    f_label = load_font(True, 14 * scale)
    f_sublabel = load_font(False, 11 * scale)
    f_badge = load_font(True, 9 * scale)
    f_val = load_font(True, 11 * scale)
    f_tick = load_font(False, 12 * scale)
    f_legend = load_font(False, 13 * scale)
    f_footer = load_font(False, 11 * scale)

    # Header
    margin_x = 36 * scale
    draw.text(
        (margin_x, 22 * scale),
        title,
        fill=TEXT_DARK,
        font=f_title,
    )
    draw.text(
        (margin_x, 56 * scale),
        subtitle,
        fill=TEXT_MUTED,
        font=f_subtitle,
    )

    # Two side-by-side panels
    top_y = 94 * scale
    bottom_y = H - 54 * scale
    gap = 24 * scale
    left_label_w = 224 * scale
    avail_w = W - 2 * margin_x - left_label_w - gap
    left_panel_w = int(avail_w * 0.54)
    right_panel_w = avail_w - left_panel_w

    p1_x0 = margin_x + left_label_w
    p1_x1 = p1_x0 + left_panel_w
    p2_x0 = p1_x1 + gap
    p2_x1 = p2_x0 + right_panel_w

    draw.text((margin_x + 4 * scale, top_y + 14 * scale), key, fill=TEXT_DARK, font=f_panel)
    badge_styles = ((NATIVE_BG, NATIVE_BORDER, NATIVE_TEXT), (QUANT_BG, QUANT_BORDER, QUANT_TEXT))
    x = margin_x + 4 * scale
    for badge, style in zip(badges, badge_styles):
        x += draw_pill(draw, x, top_y + 39 * scale, badge, *style, f_badge, scale) + 8 * scale

    bounds = [(p1_x0, p1_x1), (p2_x0, p2_x1)]
    for (x0, x1), panel in zip(bounds, panels, strict=True):
        draw.rounded_rectangle(
            [x0, top_y, x1, bottom_y],
            radius=12 * scale,
            fill=PANEL_BG,
            outline=PANEL_BORDER,
            width=1 * scale,
        )
        draw.text((x0 + 18 * scale, top_y + 14 * scale), panel.title, fill=TEXT_DARK, font=f_panel)

    # Legends stacked neatly below each panel title (left-aligned)
    def draw_legend_left(x_left: int, y_mid: int, items: list[tuple[str, tuple[int, int, int]]]) -> None:
        cur_x = x_left
        for text, color in items:
            draw.rounded_rectangle(
                [cur_x, y_mid - 6 * scale, cur_x + 12 * scale, y_mid + 6 * scale],
                radius=3 * scale,
                fill=color,
            )
            cur_x += 17 * scale
            bbox = draw.textbbox((0, 0), text, font=f_legend)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.text((cur_x, y_mid - th / 2 - 2 * scale), text, fill=TEXT_MUTED, font=f_legend)
            cur_x += tw + 18 * scale

    plot_top = top_y + 72 * scale
    plot_bottom = bottom_y - 34 * scale
    plot_bounds = []
    for (left, right), panel, pad in zip(bounds, panels, (122, 126), strict=True):
        draw_legend_left(
            left + 18 * scale, top_y + 46 * scale, [(label, color) for _, label, color in panel.series]
        )
        plot_bounds.append((left + 18 * scale, right - pad * scale))

    # Gridlines & X-axis ticks
    def draw_grid(in_x0: int, in_x1: int, max_val: float, ticks: list[int]) -> None:
        for t in ticks:
            gx = in_x0 + (t / max_val) * (in_x1 - in_x0)
            draw.line([(gx, plot_top), (gx, plot_bottom)], fill=GRID, width=1 * scale)
            txt = str(t)
            bbox = draw.textbbox((0, 0), txt, font=f_tick)
            tw = bbox[2] - bbox[0]
            draw.text((gx - tw / 2, plot_bottom + 8 * scale), txt, fill=TEXT_SUBTLE, font=f_tick)
        draw.line([(in_x0, plot_top), (in_x0, plot_bottom)], fill=(148, 163, 184), width=1 * scale)

    for (left, right), panel in zip(plot_bounds, panels, strict=True):
        draw_grid(left, right, panel.maximum, range(0, panel.maximum + 1, panel.tick))

    group_gap = 20 * scale if divider is not None else 0
    row_h = (plot_bottom - plot_top - group_gap) / len(rows)
    for idx, exp in enumerate(rows):
        extra = group_gap if divider is not None and idx >= divider else 0
        ry0 = plot_top + idx * row_h + extra
        ry1 = ry0 + row_h
        ry_mid = (ry0 + ry1) / 2
        primary = exp["primary"]

        if idx == divider:
            div_y = ry0 - group_gap / 2
            draw_dashed_hline(
                draw, margin_x, p1_x0 - 12 * scale, div_y, DIVIDER_COLOR, 1 * scale, 6 * scale, 5 * scale
            )
            draw_dashed_hline(
                draw,
                p1_x0 + 10 * scale,
                p1_x1 - 10 * scale,
                div_y,
                DIVIDER_COLOR,
                1 * scale,
                6 * scale,
                5 * scale,
            )
            draw_dashed_hline(
                draw,
                p2_x0 + 10 * scale,
                p2_x1 - 10 * scale,
                div_y,
                DIVIDER_COLOR,
                1 * scale,
                6 * scale,
                5 * scale,
            )
        elif idx > 0:
            draw.line(
                [(p1_x0 + 10 * scale, ry0), (p1_x1 - 10 * scale, ry0)],
                fill=(238, 242, 246),
                width=1 * scale,
            )
            draw.line(
                [(p2_x0 + 10 * scale, ry0), (p2_x1 - 10 * scale, ry0)],
                fill=(238, 242, 246),
                width=1 * scale,
            )

        # Left label card with color-coded accent bar
        card_x0 = margin_x
        card_x1 = p1_x0 - 12 * scale
        card_y0 = ry0 + 6 * scale
        card_y1 = ry1 - 6 * scale
        card_bg = NATIVE_BG if primary else QUANT_BG
        card_border = NATIVE_BORDER if primary else QUANT_BORDER
        accent_col = NATIVE_ACCENT if primary else QUANT_ACCENT

        draw.rounded_rectangle(
            [card_x0, card_y0, card_x1, card_y1],
            radius=8 * scale,
            fill=card_bg,
            outline=card_border,
            width=1 * scale,
        )
        draw.rounded_rectangle(
            [card_x0, card_y0, card_x0 + 5 * scale, card_y1],
            radius=3 * scale,
            fill=accent_col,
        )

        tx = card_x0 + 13 * scale
        draw.text((tx, ry_mid - 27 * scale), exp["label"], fill=TEXT_DARK, font=f_label)
        draw.text((tx, ry_mid - 10 * scale), exp["sublabel"], fill=TEXT_SUBTLE, font=f_sublabel)
        style = 0 if primary else 1
        draw_pill(draw, tx, ry_mid + 8 * scale, badges[style], *badge_styles[style], f_badge, scale)

        for (left, right), panel in zip(plot_bounds, panels, strict=True):
            count = len(panel.series)
            bar_h = (20 if count == 3 else 26) * scale
            gap = (6 if count == 3 else 8) * scale
            start = ry_mid - (count * bar_h + (count - 1) * gap) / 2
            unit = (right - left) / panel.maximum
            for j, (metric, _, color) in enumerate(panel.series):
                top = start + j * (bar_h + gap)
                mid = top + bar_h / 2
                y = mid - 7 * scale
                if metric not in exp:
                    missing = exp.get("missing", "Not measured")
                    draw.text((left + 10 * scale, y), missing, font=f_val, fill=TEXT_SUBTLE)
                    continue
                value, ci = exp[metric]
                upper = value + (ci or 0)
                if upper > panel.maximum or value < 0:
                    raise ValueError(f"{metric} outside plot range for {exp['label']}")
                draw_rounded_bar(draw, left, top, left + unit * value, top + bar_h, color, 4 * scale)
                label = f"{value:,.{panel.digits}f}"
                if ci is not None:
                    draw_ci_whisker(
                        draw,
                        left + unit * max(0, value - ci),
                        left + unit * upper,
                        mid,
                        (5 if count == 3 else 6) * scale,
                        scale,
                    )
                    label += f" ± {ci:,.{panel.digits}f}"
                show_delta = metric in exp.get("deltas", ())
                if show_delta:
                    pct = (value / rows[0][metric][0] - 1) * 100
                    label += f" ({pct:+.{panel.percent_digits}f}%)"
                x = left + unit * upper + 7 * scale
                draw.text((x, y), label, fill=TEXT_DARK if show_delta else TEXT_MUTED, font=f_val)

    # Footer
    draw.text(
        (margin_x, bottom_y + 14 * scale),
        footer,
        fill=TEXT_SUBTLE,
        font=f_footer,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img = img.resize((W // scale, H // scale), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG", optimize=True)
    print(f"Wrote {out_path} ({final_img.width}x{final_img.height})")


PRECISION = ("NATIVE WEIGHTS", "QUANTIZED")
CONCURRENCY = [("c4", "4-req concurrent", COL_C4), ("c8", "8-req concurrent", COL_C8)]


def render(out_path: Path) -> None:
    render_chart(
        out_path,
        title="Inkling 2 Mini on Single DGX Spark — Decode Throughput (Mean ± 95% CI, n=5)",
        subtitle="GB10 (SM 12.1, 119 GiB) · vLLM + Inco AI DFlash2 (7 draft tokens) · GB10-tuned Humming SM12x kernels · Error bars = 95% Student-t CI (df=4)",
        key="Target Precision",
        badges=PRECISION,
        rows=historical_results(),
        divider=2,
        panels=[
            Panel(
                "Single-Request Decode (tok/s)",
                85,
                20,
                [
                    ("coding", "Coding (greedy)", COL_CODING),
                    ("sampled", "Sampled (high)", COL_SAMPLED),
                    ("dec41k", "Decode @ 41K", COL_DEC41K),
                ],
            ),
            Panel("Concurrent Throughput (tok/s)", 215, 50, CONCURRENCY),
        ],
        footer="Source · docs/inkling-2-mini-optimization-benchmarks.md (Section 8) · n=5 runs per benchmark · NATIVE WEIGHTS = no additional target weight quantization · QUANTIZED = target dense/head/coda quant · % vs. Baseline",
    )


def estimate(stats, expected):
    """Use the same valid-round means and two-sided t intervals as the harness."""
    if stats["n"] != expected or stats["ci95"] is None:
        raise ValueError(f"Expected {expected} valid rounds with an interval")
    return stats["mean"], stats["ci95"]


def context_rows(configs):
    rows = []
    for n, count in [(40960, 2), (131072, 1), (261120, 1)]:
        key = "decode_41k" if n == 40960 else f"decode_{n}"
        for i in range(count):
            row = {"label": f"{n:,} tokens" + (" · " + "AB"[i] if count == 2 else ""), "primary": True}
            lengths = []
            hashes = set()
            for server in ("k7f", "kv8"):
                trial = configs[f"{server}-{n}"][key]["tps"]["rounds"][i]
                (request,) = trial["requests"]
                if not trial["valid"] or request["prompt_tokens"] != n or request["needles_found"] != 3:
                    raise ValueError(f"Invalid retrieval measurement for {server} at {n}")
                hashes.add(request["prompt_sha256"])
                lengths.append(str(request["completion_tokens"]))
                row[server] = (request["decode_tps"], None)
                row[server + "_time"] = (request["total_s"], None)
            if len(hashes) != 1:
                raise ValueError(f"KV comparison at {n} requires identical prompts")
            row["sublabel"] = "Output tokens   " + "  /  ".join(lengths)
            rows.append(row)
    return rows


def render_validation(out_dir: Path):
    with gzip.open(ARCHIVE, "rt") as source:
        data = json.load(source)
    configs = {c["label"]: c for c in data["configs"]}
    servers = {s["label"]: s for s in data["servers"]}

    def chart(name, title, subtitle, footer, **options):
        render_chart(
            out_dir / f"inkling-2-mini-gb10-{name}.png",
            title=f"Inkling 2 Mini on Single DGX Spark — {title}",
            subtitle=f"12 December 2026 · GB10 · vLLM + DFlash2 · {subtitle}",
            footer=f"Source · {ARCHIVE.name}   /   {footer}",
            **options,
        )

    full = []
    for run, label, detail, native in [
        ("ref", "DFlash2 baseline", "Stock target and draft", True),
        ("strict", "Draft only", "Stock target · lossless profile", True),
        ("k7c-full", "NVFP4 draft head", "k7c · NVFP4 target", False),
        ("head8-full", "MXFP8 draft head", "head8 · NVFP4 target", False),
        ("k7d-full", "NVFP4 draft head", "k7d · NVFP4 target", False),
    ]:
        cfg = configs[run]
        row = {
            "label": label,
            "sublabel": detail,
            "primary": native,
            "coding": estimate(cfg["coding"]["tps"], 2),
        }
        if run != "ref":
            row["deltas"] = ("coding",)
        if "sampled" in cfg:
            row["sampled"] = estimate(cfg["sampled"]["tps"], 2)
        full.append(row)
    chart(
        "decode",
        "512-Token Decode Throughput",
        "7 proposals · Two rounds per workload · Mean ± 95% Student-t CI · Coding change vs. DFlash2 baseline",
        "Four coding prompts and three sampled prompts per round. The wide MXFP8 interval reflects variation across just two sampled rounds.",
        rows=full,
        divider=2,
        key="Target Precision",
        badges=PRECISION,
        panels=[
            Panel(
                "Greedy Coding (tok/s)",
                80,
                20,
                [("coding", "512 output tokens", COL_CODING)],
                2,
                percent_digits=1,
            ),
            Panel(
                "Sampled Generation (tok/s)",
                140,
                20,
                [("sampled", "512 output tokens · temperature 0.6", COL_SAMPLED)],
                2,
            ),
        ],
    )

    short = []
    for run, label in [
        ("k7a", "7 proposals"),
        ("k5", "5 proposals"),
        ("k7b", "7 proposals"),
        ("k3", "3 proposals"),
        ("k7c", "7 proposals"),
        ("head8", "MXFP8 draft head"),
        ("k7d", "7 proposals"),
        ("pf4096", "4,096 prefill budget"),
        ("mmap", "Default loader"),
        ("k7e", "7 proposals"),
    ]:
        cfg = configs[run]
        control = run.startswith("k7")
        short.append(
            {
                "label": label,
                "sublabel": run + (" · NVFP4 draft head" if control else " · single change"),
                "primary": control,
                "coding": estimate(cfg["coding"]["tps"], 6),
                "c4": estimate(cfg["concurrency"]["4"], 6),
                "c8": estimate(cfg["concurrency"]["8"], 6),
            }
        )
    chart(
        "short",
        "Short-Output Throughput",
        "NVFP4 target · Six rounds per workload · Mean ± 95% Student-t CI · Runs in launch order",
        "Controls use 7 proposals, an NVFP4 draft head, a 2,048-token scheduling budget and eager loading. Concurrent rates include prefill and batch completion.",
        rows=short,
        key="NVFP4 Runs",
        badges=("CONTROL", "VARIANT"),
        panels=[
            Panel(
                "Single-Request Decode (tok/s)",
                125,
                25,
                [("coding", "Greedy coding · 96 output tokens", COL_CODING)],
            ),
            Panel(
                "Concurrent Throughput (tok/s)",
                350,
                50,
                [("c4", "4 requests × 64 tokens", COL_C4), ("c8", "8 requests × 64 tokens", COL_C8)],
            ),
        ],
    )

    budgets = []
    for run in ("k7d", "pf4096", "k7e"):
        budget = servers[run]["scheduled_tokens"]
        mixed = configs[run + "-mixed"]["mixed"]
        budgets.append(
            {
                "label": f"{budget:,} tokens",
                "sublabel": f"{run} · chat {mixed['active_chat_tps']['mean']:.2f} tok/s",
                "primary": budget == 2048,
                "prefill": estimate(configs[run + "-pf"]["prefill_32k"], 3),
                "p95": estimate(mixed["p95_stream_gap_ms"], 2),
                "peak": estimate(mixed["max_stream_gap_ms"], 2),
            }
        )
    chart(
        "prefill",
        "Prefill and Active Chat Latency",
        "NVFP4 · 32,768 input tokens · Three isolated prefills and two mixed rounds per server · Mean ± 95% Student-t CI",
        "Mixed rounds start a long prefill while a 256-token chat is streaming. Gaps measure pauses between batches of streamed tokens. Shorter gaps are better.",
        rows=budgets,
        key="Scheduling Budget",
        badges=("DEFAULT", "LARGER"),
        panels=[
            Panel(
                "Isolated Prefill (tok/s)",
                3600,
                600,
                [("prefill", "Prompt tokens / time to first token", COL_CODING)],
                0,
            ),
            Panel(
                "Active Chat Pauses (ms)",
                1800,
                300,
                [("p95", "Per-chat p95", COL_C4), ("peak", "Per-chat maximum", COL_C8)],
                0,
            ),
        ],
    )

    startup = []
    for run in ("k7d", "mmap", "k7e"):
        server = servers[run]
        eager = "eager" in server["command"]
        startup.append(
            {
                "label": "Eager loading" if eager else "Default loading",
                "sublabel": f"{run} · {server['peak_anon_mib'] / 1024:.1f} GiB peak anon. RAM",
                "primary": eager,
                "weights": (server["weight_load_s"], None),
                "model": (server["load_s"], None),
                "ready": (server["ready_s"], None),
            }
        )
    chart(
        "startup",
        "Server Startup Time",
        "NVFP4 · Shared compilation cache · Local EXT4 storage · One observation per launch · Lower is better",
        "Model loading includes weight loading. Ready time includes model loading and ends at the first successful health check, polled roughly every four seconds.",
        rows=startup,
        key="Weight Loader",
        badges=("EAGER", "DEFAULT"),
        panels=[
            Panel(
                "Loading Time (s)",
                110,
                20,
                [("weights", "First weight load", COL_CODING), ("model", "Model load", COL_SAMPLED)],
                2,
            ),
            Panel("Time to Ready (s)", 140, 20, [("ready", "Launch to /health", COL_C4)], 0),
        ],
    )
    chart(
        "context",
        "Long-Context Retrieval",
        "NVFP4 target · BF16 and FP8 KV caches · One request per bar · Matched prompts with natural stopping",
        "Each pair shows BF16 / FP8 output lengths. Decode includes reasoning. Total time includes prefill and generation. All three exhibit labels were retrieved in every plotted answer.",
        rows=context_rows(configs),
        key="Prompt Length",
        badges=("3/3 LABELS",),
        panels=[
            Panel(
                "Decode Throughput (tok/s)",
                80,
                20,
                [("k7f", "BF16 KV", COL_CODING), ("kv8", "FP8 KV", COL_SAMPLED)],
                2,
            ),
            Panel(
                "Total Request Time (s) · Lower Is Better",
                180,
                30,
                [("k7f_time", "BF16 KV", COL_CODING), ("kv8_time", "FP8 KV", COL_SAMPLED)],
                2,
            ),
        ],
    )


def render_generation(out_dir: Path):
    archive = DOCS / "results/2026-12-12-long-generation.json.gz"
    with gzip.open(archive, "rt") as source:
        data = json.load(source)["generation"]
    controls = data["current"]["requests"]
    budgeted = data["cap7"]["requests"]
    names = {
        "python_ttl_lru": "Python TTL cache",
        "typescript_async_map": "TypeScript async map",
        "rust_log_aggregator": "Rust log aggregator",
        "postgres_event_analytics": "PostgreSQL analytics",
        "python_scheduler": "Python scheduler",
        "rust_store": "Rust key-value store",
    }
    title = "Inkling 2 Mini on Single DGX Spark — "
    subtitle = "12 December 2026 · GB10 · NVFP4 · DFlash2 with 7 proposals · "

    def series(key):
        return [(key, "No thinking budget", COL_CODING), (key + "_512", "512 thinking tokens", COL_C8)]

    tasks = []
    for base, trial in zip(controls, budgeted, strict=True):
        if base["prompt_sha256"] != trial["prompt_sha256"]:
            raise ValueError("Mismatched long-generation prompts")
        row = {
            "label": names[base["task"]],
            "sublabel": "No budget · " + ("stopped" if base["complete"] else "hit limit"),
            "primary": trial["complete"],
            "missing": "No visible answer within 4,096 tokens",
        }
        for request, suffix in [(base, ""), (trial, "_512")]:
            if request["first_answer_s"] is not None:
                row["time" + suffix] = (request["first_answer_s"], None)
                row["chars" + suffix] = (request["answer_chars"], None)
        tasks.append(row)
    render_chart(
        out_dir / "inkling-2-mini-gb10-answers.png",
        title=title + "Time to Visible Code",
        subtitle=subtitle
        + "First paired run · One greedy request per task and setting · 4,096 total tokens including reasoning · Natural stopping",
        key="Coding task",
        badges=["512 · STOPPED", "512 · HIT LIMIT"],
        rows=tasks,
        panels=[
            Panel("First Visible Answer (s) · Lower Is Better", 35, 5, series("time"), 1),
            Panel("Visible Answer Length (characters)", 12000, 2000, series("chars"), 0),
        ],
        footer=f"Source · {archive.name}   /   Timing starts at request submission. Length includes partial answers. A natural stop does not establish correctness.",
    )

    bands = []
    for start, end in [(0, 1), (1, 4), (4, 8), (8, 16), (16, 32)]:
        row = {"label": f"{start * 128 + 1:,} – {end * 128:,}", "primary": True}
        coverage = []
        for requests, suffix in [(controls, ""), (budgeted, "_512")]:
            windows = [w for r in requests for w in r["windows"][start:end]]
            count = sum(w["end"] - w["start"] for w in windows)
            coverage.append(f"{count:,}")
            if not all(w["steps"] for w in windows):
                raise ValueError("Unaligned speculative decoding counters")
            row["step" + suffix] = (count / sum(w["steps"] for w in windows), None)
            row["rate" + suffix] = (count / sum(w["seconds"] for w in windows), None)
        row["sublabel"] = "Tokens   " + "  /  ".join(coverage)
        bands.append(row)
    render_chart(
        out_dir / "inkling-2-mini-gb10-generation.png",
        title=title + "How Decode Speed Changes During Generation",
        subtitle=subtitle
        + "Six coding tasks pooled by output position · Includes reasoning and incomplete answers · First paired run",
        key="Output position",
        badges=["6 PROMPTS"],
        rows=bands,
        panels=[
            Panel("Emitted Tokens per Verification Step", 7, 1, series("step"), 2),
            Panel("Decode Rate (tokens/s)", 150, 25, series("rate"), 1),
        ],
        footer=f"Source · {archive.name}   /   Approximate 128-token windows follow stream boundaries. The first token is excluded. Natural stops reduce coverage in the final band.",
    )


if __name__ == "__main__":
    render(DOCS / "inkling-2-mini-tps-comparison.png")
    render_validation(DOCS)
    render_generation(DOCS)
