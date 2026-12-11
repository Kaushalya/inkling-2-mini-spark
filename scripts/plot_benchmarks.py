#!/usr/bin/env python3
"""Generate the Inkling 2 Mini single-DGX-Spark TPS comparison figure.

Data matches docs/inkling-2-mini-optimization-benchmarks.md (Phase 1/2 sweep
and GB10 Humming kernel tuning A/B sweep). Uses Pillow with 2x supersampling.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Ordered progression of major experiments from docs/inkling-2-mini-optimization-benchmarks.md
EXPERIMENTS = [
    {
        "label": "Baseline",
        "sublabel": "dflash2 profile",
        "packaged": True,
        "lossless": True,
        "coding": 55.77,
        "sampled": 50.91,
        "dec41k": 47.03,
        "c4": 107.91,
        "c8": 178.35,
    },
    {
        "label": "DFlash2 Quant",
        "sublabel": "exp2 (untuned kernels)",
        "packaged": False,
        "lossless": True,
        "coding": 59.04,
        "sampled": 54.22,
        "dec41k": 51.36,
        "c4": 114.70,
        "c8": 178.16,
    },
    {
        "label": "Tuned Lossless",
        "sublabel": "lossless profile (GB10 tune)",
        "packaged": True,
        "lossless": True,
        "coding": 63.14,
        "sampled": None,
        "dec41k": None,
        "c4": 126.63,
        "c8": 213.82,
    },
    {
        "label": "Target Dense MXFP8",
        "sublabel": "exp5 (BF16 lm_head)",
        "packaged": False,
        "lossless": False,
        "coding": 70.88,
        "sampled": 60.42,
        "dec41k": 49.08,
        "c4": 121.09,
        "c8": 177.20,
    },
    {
        "label": "Full MXFP8",
        "sublabel": "mxfp8 profile (exp6)",
        "packaged": True,
        "lossless": False,
        "coding": 73.40,
        "sampled": 68.41,
        "dec41k": 60.11,
        "c4": 126.10,
        "c8": 191.10,
    },
    {
        "label": "MXFP8 + NVFP4 Coda",
        "sublabel": "exp15 (hybrid MoE)",
        "packaged": False,
        "lossless": False,
        "coding": 73.23,
        "sampled": 63.36,
        "dec41k": 57.69,
        "c4": 137.01,
        "c8": 204.59,
    },
    {
        "label": "Full NVFP4 + Tune",
        "sublabel": "nvfp4 profile (exp14)",
        "packaged": True,
        "lossless": False,
        "coding": 71.96,
        "sampled": 75.97,
        "dec41k": 58.36,
        "c4": 140.30,
        "c8": 207.94,
    },
]

# Palette (high contrast on clean light canvas, colorblind-friendly)
BG = (255, 255, 255)
PANEL_BG = (248, 250, 252)
PANEL_BORDER = (226, 232, 240)
GRID = (226, 232, 240)
TEXT_DARK = (15, 23, 42)
TEXT_MUTED = (71, 85, 105)
TEXT_SUBTLE = (100, 116, 139)

# Lossless vs. Quantized badge & card accents
LOSSLESS_BG = (236, 253, 245)       # Emerald 50
LOSSLESS_BORDER = (110, 231, 183)   # Emerald 300
LOSSLESS_TEXT = (6, 95, 70)         # Emerald 800
LOSSLESS_ACCENT = (16, 185, 129)    # Emerald 500

QUANT_BG = (245, 243, 255)          # Violet 50
QUANT_BORDER = (196, 181, 253)      # Violet 300
QUANT_TEXT = (91, 33, 182)          # Violet 800
QUANT_ACCENT = (124, 58, 237)       # Violet 600

DIVIDER_COLOR = (148, 163, 184)     # Slate 400

COL_CODING = (37, 99, 235)     # Blue 600
COL_SAMPLED = (16, 185, 129)   # Emerald 500
COL_DEC41K = (245, 158, 11)    # Amber 500

COL_C4 = (99, 102, 241)        # Indigo 500
COL_C8 = (15, 118, 110)        # Teal 700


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
    # Square off the left edge so bars sit flush on the axis
    if x1 - x0 > r:
        draw.rectangle([x0, y0, x0 + r, y1], fill=color)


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


def render(out_path: Path) -> None:
    scale = 2
    W, H = 1480 * scale, 840 * scale
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(True, 26 * scale)
    f_subtitle = load_font(False, 14 * scale)
    f_panel = load_font(True, 16 * scale)
    f_label = load_font(True, 14 * scale)
    f_sublabel = load_font(False, 11 * scale)
    f_badge = load_font(True, 9 * scale)
    f_val = load_font(True, 12 * scale)
    f_na = load_font(False, 11 * scale)
    f_tick = load_font(False, 12 * scale)
    f_legend = load_font(False, 13 * scale)
    f_footer = load_font(False, 11 * scale)

    # Header
    margin_x = 36 * scale
    draw.text(
        (margin_x, 22 * scale),
        "Inkling 2 Mini on Single DGX Spark — Decode Throughput (TPS)",
        fill=TEXT_DARK,
        font=f_title,
    )
    draw.text(
        (margin_x, 56 * scale),
        "GB10 (SM 12.1, 119 GiB) · vLLM + Inco AI DFlash2 (7 draft tokens) · Humming SM12x kernels · 262K max context",
        fill=TEXT_MUTED,
        font=f_subtitle,
    )

    # Two side-by-side panels
    top_y = 94 * scale
    bottom_y = 784 * scale
    gap = 24 * scale
    left_label_w = 222 * scale
    avail_w = W - 2 * margin_x - left_label_w - gap
    left_panel_w = int(avail_w * 0.54)
    right_panel_w = avail_w - left_panel_w

    p1_x0 = margin_x + left_label_w
    p1_x1 = p1_x0 + left_panel_w
    p2_x0 = p1_x1 + gap
    p2_x1 = p2_x0 + right_panel_w

    # Left column badge legend above Y-axis labels
    draw.text((margin_x + 4 * scale, top_y + 14 * scale), "Target Precision", fill=TEXT_DARK, font=f_panel)
    w_l = draw_pill(
        draw,
        margin_x + 4 * scale,
        top_y + 39 * scale,
        "LOSSLESS",
        LOSSLESS_BG,
        LOSSLESS_BORDER,
        LOSSLESS_TEXT,
        f_badge,
        scale,
    )
    draw_pill(
        draw,
        margin_x + 4 * scale + w_l + 8 * scale,
        top_y + 39 * scale,
        "QUANTIZED",
        QUANT_BG,
        QUANT_BORDER,
        QUANT_TEXT,
        f_badge,
        scale,
    )

    for x0, x1, title in [
        (p1_x0, p1_x1, "Single-Request Decode (tok/s)"),
        (p2_x0, p2_x1, "Concurrent Aggregate Decode (tok/s)"),
    ]:
        draw.rounded_rectangle(
            [x0, top_y, x1, bottom_y],
            radius=12 * scale,
            fill=PANEL_BG,
            outline=PANEL_BORDER,
            width=1 * scale,
        )
        draw.text((x0 + 18 * scale, top_y + 14 * scale), title, fill=TEXT_DARK, font=f_panel)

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

    draw_legend_left(
        p1_x0 + 18 * scale,
        top_y + 46 * scale,
        [("Coding (greedy)", COL_CODING), ("Sampled (high)", COL_SAMPLED), ("Decode @ 41K", COL_DEC41K)],
    )
    draw_legend_left(
        p2_x0 + 18 * scale,
        top_y + 46 * scale,
        [("4-req concurrent", COL_C4), ("8-req concurrent", COL_C8)],
    )

    # Plot areas inside panels
    plot_top = top_y + 72 * scale
    plot_bottom = bottom_y - 34 * scale
    p1_in_x0 = p1_x0 + 18 * scale
    p1_in_x1 = p1_x1 - 76 * scale
    p2_in_x0 = p2_x0 + 18 * scale
    p2_in_x1 = p2_x1 - 78 * scale

    p1_max = 85.0
    p2_max = 235.0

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

    draw_grid(p1_in_x0, p1_in_x1, p1_max, [0, 20, 40, 60, 80])
    draw_grid(p2_in_x0, p2_in_x1, p2_max, [0, 50, 100, 150, 200])

    # Rows (extra gap between lossless group [0..2] and quantized group [3..6])
    n_rows = len(EXPERIMENTS)
    first_quant_idx = next(i for i, e in enumerate(EXPERIMENTS) if not e["lossless"])
    group_gap = 18 * scale
    row_h = (plot_bottom - plot_top - group_gap) / n_rows
    base = EXPERIMENTS[0]

    for idx, exp in enumerate(EXPERIMENTS):
        extra = group_gap if idx >= first_quant_idx else 0
        ry0 = plot_top + idx * row_h + extra
        ry1 = ry0 + row_h
        ry_mid = (ry0 + ry1) / 2
        is_lossless = exp["lossless"]

        # Dashed group divider between lossless and quantized groups
        if idx == first_quant_idx:
            div_y = ry0 - group_gap / 2
            draw_dashed_hline(draw, margin_x, p1_x0 - 12 * scale, div_y, DIVIDER_COLOR, 1 * scale, 6 * scale, 5 * scale)
            draw_dashed_hline(draw, p1_x0 + 10 * scale, p1_x1 - 10 * scale, div_y, DIVIDER_COLOR, 1 * scale, 6 * scale, 5 * scale)
            draw_dashed_hline(draw, p2_x0 + 10 * scale, p2_x1 - 10 * scale, div_y, DIVIDER_COLOR, 1 * scale, 6 * scale, 5 * scale)
        elif idx > 0:
            draw.line([(p1_x0 + 10 * scale, ry0), (p1_x1 - 10 * scale, ry0)], fill=(238, 242, 246), width=1 * scale)
            draw.line([(p2_x0 + 10 * scale, ry0), (p2_x1 - 10 * scale, ry0)], fill=(238, 242, 246), width=1 * scale)

        # Left label card with color-coded accent bar (green = lossless, violet = quantized)
        card_x0 = margin_x
        card_x1 = p1_x0 - 12 * scale
        card_y0 = ry0 + 4 * scale
        card_y1 = ry1 - 4 * scale
        if exp["packaged"]:
            card_bg = LOSSLESS_BG if is_lossless else QUANT_BG
            card_border = LOSSLESS_BORDER if is_lossless else QUANT_BORDER
        else:
            card_bg = (248, 250, 252)
            card_border = (226, 232, 240)
        accent_col = LOSSLESS_ACCENT if is_lossless else QUANT_ACCENT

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

        # Left Y-axis text + badge
        tx = card_x0 + 13 * scale
        lbl_color = TEXT_DARK if exp["packaged"] else TEXT_MUTED
        draw.text((tx, ry_mid - 27 * scale), exp["label"], fill=lbl_color, font=f_label)
        draw.text((tx, ry_mid - 10 * scale), exp["sublabel"], fill=TEXT_SUBTLE, font=f_sublabel)
        if is_lossless:
            draw_pill(draw, tx, ry_mid + 8 * scale, "LOSSLESS", LOSSLESS_BG, LOSSLESS_BORDER, LOSSLESS_TEXT, f_badge, scale)
        else:
            draw_pill(draw, tx, ry_mid + 8 * scale, "QUANTIZED", QUANT_BG, QUANT_BORDER, QUANT_TEXT, f_badge, scale)

        # Panel 1: 3 bars (coding, sampled, dec41k)
        bar_h1 = 17 * scale
        bar_gap1 = 4 * scale
        total_h1 = 3 * bar_h1 + 2 * bar_gap1
        y_start1 = ry_mid - total_h1 / 2
        p1_series = [
            (exp["coding"], COL_CODING, base["coding"], exp["label"] in ("Tuned Lossless", "Full MXFP8")),
            (exp["sampled"], COL_SAMPLED, base["sampled"], exp["label"] == "Full NVFP4 + Tune"),
            (exp["dec41k"], COL_DEC41K, base["dec41k"], exp["label"] == "Full MXFP8"),
        ]
        for j, (val, col, bval, show_delta) in enumerate(p1_series):
            by0 = y_start1 + j * (bar_h1 + bar_gap1)
            by1 = by0 + bar_h1
            if val is None:
                draw.text((p1_in_x0 + 6 * scale, by0 + 2 * scale), "— (not run in A/B sweep)", fill=TEXT_SUBTLE, font=f_na)
                continue
            bx1 = p1_in_x0 + (val / p1_max) * (p1_in_x1 - p1_in_x0)
            draw_rounded_bar(draw, p1_in_x0, by0, bx1, by1, col, 4 * scale)
            pct = (val - bval) / bval * 100.0
            vtxt = f"{val:.1f} (+{pct:.0f}%)" if show_delta else f"{val:.1f}"
            draw.text((bx1 + 6 * scale, by0 + 2 * scale), vtxt, fill=TEXT_DARK if show_delta else TEXT_MUTED, font=f_val)

        # Panel 2: 2 bars (4-req, 8-req)
        bar_h2 = 22 * scale
        bar_gap2 = 6 * scale
        total_h2 = 2 * bar_h2 + bar_gap2
        y_start2 = ry_mid - total_h2 / 2
        p2_series = [
            (exp["c4"], COL_C4, base["c4"], exp["label"] in ("Tuned Lossless", "Full NVFP4 + Tune")),
            (exp["c8"], COL_C8, base["c8"], exp["label"] in ("Tuned Lossless", "Full NVFP4 + Tune")),
        ]
        for j, (val, col, bval, show_delta) in enumerate(p2_series):
            by0 = y_start2 + j * (bar_h2 + bar_gap2)
            by1 = by0 + bar_h2
            bx1 = p2_in_x0 + (val / p2_max) * (p2_in_x1 - p2_in_x0)
            draw_rounded_bar(draw, p2_in_x0, by0, bx1, by1, col, 4 * scale)
            pct = (val - bval) / bval * 100.0
            vtxt = f"{val:.1f} (+{pct:.0f}%)" if show_delta else f"{val:.1f}"
            draw.text((bx1 + 6 * scale, by0 + 4 * scale), vtxt, fill=TEXT_DARK if show_delta else TEXT_MUTED, font=f_val)

    # Footer
    draw.text(
        (margin_x, bottom_y + 14 * scale),
        "Source: docs/inkling-2-mini-optimization-benchmarks.md · LOSSLESS = zero extra target quantization · QUANTIZED = target dense/head/coda quantized · % gain vs. Baseline",
        fill=TEXT_SUBTLE,
        font=f_footer,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img = img.resize((W // scale, H // scale), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG", optimize=True)
    print(f"Wrote {out_path} ({final_img.width}x{final_img.height})")


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    render(repo_root / "docs" / "inkling-2-mini-tps-comparison.png")
