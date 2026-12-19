"""Lightweight Pillow builder generating 11 crisp 1920x1080 PNG slides (<5 MB total)
for the Kaggle T4 GPU Kokoro-82M narrated walkthrough video (zero heavy compute).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
STAGING_DIR = PROJECT_ROOT / "video_assets_staging"
SLIDES_DIR = STAGING_DIR / "slides"

W, H = 1920, 1080

# Colors (slate dark + cobalt blue + emerald teal + subtle light canvas for chart slides)
BG_DARK = (11, 18, 32)
CARD_DARK = (21, 32, 51)
BORDER_DARK = (51, 65, 85)
TEXT_WHITE = (248, 250, 252)
TEXT_MUTED = (148, 163, 184)
ACCENT_BLUE = (59, 130, 246)
ACCENT_CYAN = (56, 189, 248)
ACCENT_TEAL = (20, 184, 166)
ACCENT_GREEN = (34, 197, 94)
ACCENT_AMBER = (245, 158, 11)
ACCENT_RED = (239, 68, 68)
BG_LIGHT = (248, 250, 252)


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        candidates = [
            "/System/Library/Fonts/Supplemental/Courier New Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_header_bar(
    draw: ImageDraw.ImageDraw,
    badge: str,
    title: str,
    subtitle: str,
    badge_color: tuple[int, int, int] = ACCENT_BLUE,
    dark: bool = False,
) -> None:
    fg = TEXT_WHITE if dark else (15, 23, 42)
    sub_fg = TEXT_MUTED if dark else (71, 85, 105)
    # Badge pill
    f_badge = load_font(22, bold=True)
    bbox = draw.textbbox((0, 0), badge, font=f_badge)
    bw = (bbox[2] - bbox[0]) + 34
    draw.rounded_rectangle((72, 40, 72 + bw, 82), radius=20, fill=badge_color)
    draw.text((89, 48), badge, font=f_badge, fill=(255, 255, 255))

    # Top-right brand mark
    f_brand = load_font(20, bold=False)
    brand = "Advent of TabPFN-4  ·  4M AML + 2.86M Energy"
    bb = draw.textbbox((0, 0), brand, font=f_brand)
    draw.text((W - 72 - (bb[2] - bb[0]), 50), brand, font=f_brand, fill=sub_fg)

    # Title + takeaway subtitle
    draw.text((72, 92), title, font=load_font(44, bold=True), fill=fg)
    draw.text((72, 146), subtitle, font=load_font(24, bold=False), fill=sub_fg)


def build_chart_slide(
    chart_file: str,
    badge: str,
    title: str,
    subtitle: str,
    out_name: str,
    badge_color: tuple[int, int, int] = ACCENT_BLUE,
) -> Path:
    """Place high-DPI Matplotlib PNG cleanly on a 1920x1080 canvas with bottom subtitle safe zone."""
    canvas = Image.new("RGB", (W, H), BG_LIGHT)
    draw = ImageDraw.Draw(canvas)

    # Subtle top accent stripe
    draw.rectangle((0, 0, W, 8), fill=badge_color)
    draw_header_bar(draw, badge, title, subtitle, badge_color=badge_color, dark=False)

    # White rounded card framing the chart above the subtitle safe-zone (y=192..905)
    card_box = (52, 192, W - 52, 908)
    draw.rounded_rectangle(card_box, radius=18, fill=(255, 255, 255), outline=(226, 232, 240), width=2)

    im = Image.open(ASSETS_DIR / chart_file).convert("RGB")
    max_w = (W - 104) - 44
    max_h = (908 - 192) - 32
    scale = min(max_w / im.width, max_h / im.height)
    nw, nh = int(im.width * scale), int(im.height * scale)
    im_rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    px = (W - nw) // 2
    py = 192 + (908 - 192 - nh) // 2
    canvas.paste(im_rs, (px, py))

    # Subtle dark bottom band for crystal-clear burned-in subtitles
    draw.rectangle((0, 924, W, H), fill=(15, 23, 42))
    out_path = SLIDES_DIR / out_name
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def build_title_slide() -> Path:
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)

    # Decorative geometric accent bars / subtle grid lines
    for gx in range(0, W, 120):
        draw.line((gx, 0, gx, H), fill=(19, 29, 48), width=1)
    for gy in range(0, H, 120):
        draw.line((0, gy, W, gy), fill=(19, 29, 48), width=1)
    draw.rectangle((0, 0, W, 10), fill=ACCENT_BLUE)

    # Badge
    f_badge = load_font(24, bold=True)
    badge = "ADVENT OF TABPFN-4  ·  TECHNICAL WALKTHROUGH"
    bb = draw.textbbox((0, 0), badge, font=f_badge)
    draw.rounded_rectangle((110, 145, 110 + (bb[2] - bb[0]) + 42, 198), radius=26, fill=(30, 58, 138), outline=ACCENT_CYAN, width=2)
    draw.text((131, 158), badge, font=f_badge, fill=ACCENT_CYAN)

    # Main Title
    draw.text((110, 238), "Scaling TabPFN-4 Beyond", font=load_font(84, bold=True), fill=TEXT_WHITE)
    draw.text((110, 336), "the 1M-Row Wall", font=load_font(84, bold=True), fill=ACCENT_CYAN)

    # Subtitle
    draw.text(
        (110, 456),
        "4M Anti-Money-Laundering Fraud  ·  2.86M London Smart-Meter Grid  ·  7.17s KV-Cache Nightly CLI",
        font=load_font(31, bold=False),
        fill=(203, 213, 225),
    )

    # Three headline metric tiles above subtitle safe-zone
    tiles = [
        ("3.29× PR-AUC", "TabPFN-4 (4M) vs. Engineered 4M LightGBM", "0.6364 vs. 0.1935  ·  p = 0.002", ACCENT_BLUE),
        ("14.1× FASTER", "2.86M Energy Grid + 5 Quantiles in 1 Pass", "MAE 1.9700 kWh  ·  CRPS 1.3860", ACCENT_TEAL),
        ("7.17s SERVER", "Warm 4M KV-Cache Nightly Batch (10k rows)", "110× faster than TabPFN-3.5 @ 1M", ACCENT_GREEN),
    ]
    tx = 110
    tw = 540
    gap = 40
    for big, line1, line2, accent in tiles:
        box = (tx, 565, tx + tw, 775)
        draw.rounded_rectangle(box, radius=20, fill=CARD_DARK, outline=BORDER_DARK, width=2)
        draw.rectangle((tx, 565, tx + 10, 775), fill=accent)
        draw.text((tx + 36, 598), big, font=load_font(46, bold=True), fill=TEXT_WHITE)
        draw.text((tx + 36, 668), line1, font=load_font(22, bold=False), fill=(203, 213, 225))
        draw.text((tx + 36, 708), line2, font=load_font(22, bold=True), fill=accent)
        tx += tw + gap

    # Footer metadata line
    draw.text(
        (110, 825),
        "Strict Temporal Splits & Embargoes  ·  1,000-Resample Paired Block-Bootstrap 95% CIs  ·  DuckDB + Kaggle Cloud",
        font=load_font(23, bold=False),
        fill=TEXT_MUTED,
    )

    out_path = SLIDES_DIR / "01_title.png"
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def build_dashboard_overview_slide() -> Path:
    """Clean 1920x1080 dark dashboard overview card mirroring app/dashboard.py KPIs + hygiene checks."""
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 8), fill=ACCENT_CYAN)
    draw_header_bar(
        draw,
        "DASHBOARD OVERVIEW",
        "Two-Dataset Hero Study: Strict Hygiene & Zero Leakage",
        "All DuckDB ETL, LightGBM baselines, and TabPFN API jobs ran on Kaggle Cloud (31.3 GB RAM CPU)",
        badge_color=(30, 64, 175),
        dark=True,
    )

    # Top KPI row matching app/dashboard.py
    kpis = [
        ("AML TabPFN-4 (4M) PR-AUC", "0.6364", "+45.7% vs. v3.5 max  ·  p = 0.002", ACCENT_BLUE),
        ("AML Alerts@90% / 10k", "447.2", "-54.7% vs. Best GBDT (986.9)", ACCENT_CYAN),
        ("Energy TabPFN-4 (2.86M)", "1.9700 kWh", "CRPS 1.3860  ·  Peak Err 3.06%", ACCENT_TEAL),
        ("4M Warm KV-Cache Batch", "7.17s srv", "9.37s wall  ·  110× faster vs. v3.5 1M", ACCENT_GREEN),
    ]
    kx = 72
    kw = 423
    for label, val, sub, col in kpis:
        draw.rounded_rectangle((kx, 212, kx + kw, 376), radius=16, fill=CARD_DARK, outline=BORDER_DARK, width=2)
        draw.text((kx + 24, 232), label.upper(), font=load_font(17, bold=True), fill=TEXT_MUTED)
        draw.text((kx + 24, 266), val, font=load_font(40, bold=True), fill=TEXT_WHITE)
        draw.text((kx + 24, 326), sub, font=load_font(19, bold=True), fill=col)
        kx += kw + 21

    # Two side-by-side hygiene cards
    cards = [
        (
            72,
            "Dataset 1  ·  Classification  ·  IBM AML HI-Small",
            ACCENT_BLUE,
            [
                ("Source", "5,078,345 raw rows (Patterns.txt never joined)"),
                ("Spillover Fix", "Truncated <= Sep 10 23:59 (dropped 1,108 / 655 pos)"),
                ("Schema Fix", "Renamed duplicate Account -> from_account / to_account"),
                ("Split + Embargo", "Train Sep 1–8 (4.0M)  |  6.02h gap  |  Test Sep 9–10"),
                ("HT 10k Holdout", "100% positives (859, w=1.0) + negs (w=75.1939)"),
                ("Account Coverage", "35% (100k) -> 81% (1M) -> 98.6% (4M)"),
            ],
        ),
        (
            980,
            "Dataset 2  ·  Regression  ·  London Smart Meters",
            ACCENT_TEAL,
            [
                ("Source", "3,510,433 daily rows (10 GB half-hourly excluded)"),
                ("Partial-Day Fix", "Dropped 41,081 rows with energy_count < 48 first"),
                ("Leakage Drop", "Hard-dropped all 6 same-day stats + time strings"),
                ("Split + Embargo", "Train Nov '11–Oct '13 (2.86M)  |  48h gap  |  Winter"),
                ("Unseen Winter", "20k date-stratified (119 days) + 15.3k 3-coldest days"),
                ("Causal Lags", ">=1d strictly within LCLid + stdorToU kept"),
            ],
        ),
    ]
    for cx, ctitle, ccol, bullets in cards:
        draw.rounded_rectangle((cx, 412, cx + 868, 868), radius=18, fill=CARD_DARK, outline=BORDER_DARK, width=2)
        draw.rectangle((cx, 412, cx + 868, 422), fill=ccol)
        draw.text((cx + 30, 444), ctitle, font=load_font(27, bold=True), fill=TEXT_WHITE)
        draw.rounded_rectangle((cx + 675, 442, cx + 838, 480), radius=18, fill=(20, 83, 45))
        draw.text((cx + 694, 450), "5/5 PASSED", font=load_font(19, bold=True), fill=ACCENT_GREEN)
        by = 508
        for k, v in bullets:
            draw.text((cx + 30, by), f"•  {k}:", font=load_font(22, bold=True), fill=ccol)
            draw.text((cx + 260, by), v, font=load_font(21, bold=False), fill=(226, 232, 240))
            by += 56

    out_path = SLIDES_DIR / "02_dashboard_overview.png"
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def build_terminal_slide() -> Path:
    """Crisp dark-theme macOS terminal rendering the REAL captured `make dry-run` output."""
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 8), fill=ACCENT_GREEN)
    draw_header_bar(
        draw,
        "TRACK 2  ·  SWITCH-ON-TOMORROW CLI",
        "duckpfn_nightly.py: Zero-Token Pre-Flight Guard & KV-Cache Loader",
        "Dry-run by default prevents accidental spend; DuckDB stages 10k nightly rows in 0.14s",
        badge_color=(21, 128, 61),
        dark=True,
    )

    # macOS-style terminal window
    tx0, ty0, tx1, ty1 = 84, 210, W - 84, 882
    draw.rounded_rectangle((tx0, ty0, tx1, ty1), radius=18, fill=(9, 13, 22), outline=(51, 65, 85), width=2)
    draw.rounded_rectangle((tx0, ty0, tx1, ty0 + 48), radius=18, fill=(30, 41, 59))
    draw.rectangle((tx0, ty0 + 30, tx1, ty0 + 48), fill=(30, 41, 59))
    for i, col in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        draw.ellipse((tx0 + 22 + i * 28, ty0 + 16, tx0 + 38 + i * 28, ty0 + 32), fill=col)
    draw.text((tx0 + 120, ty0 + 14), "zsh — prior-labs — make dry-run (actual verified output)", font=load_font(20, mono=True), fill=(203, 213, 225))

    raw_text = Path("/tmp/make_dryrun_out.txt").read_text(encoding="utf-8")
    lines = ["$ make dry-run"] + [ln.replace("\t", "  ") for ln in raw_text.splitlines()]
    f_mono = load_font(18, mono=True)
    y = ty0 + 66
    for ln in lines[:26]:
        color = (226, 232, 240)
        if ln.startswith("$ ") or ln.startswith(".venv/bin/python"):
            color = ACCENT_CYAN
        elif '"api_usage"' in ln or '"batch_predict_est"' in ln or '"total_est"' in ln:
            color = ACCENT_GREEN
        elif ln.startswith("Loaded KV-cache") or ln.startswith("DuckDB staged"):
            color = (134, 239, 172)
        elif ln.startswith("[DRY-RUN]"):
            color = ACCENT_AMBER
        if len(ln) > 136:
            ln = ln[:133] + "..."
        draw.text((tx0 + 34, y), ln, font=f_mono, fill=color)
        y += 22.5

    out_path = SLIDES_DIR / "10_dryrun_terminal.png"
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def build_closing_slide() -> Path:
    canvas = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 10), fill=ACCENT_TEAL)
    draw_header_bar(
        draw,
        "HONEST REPORTING  ·  REPRODUCIBILITY",
        "Every Metric, Token, and Timing Verified & Reproducible",
        "Complete paired block-bootstrap artifacts, clean Kaggle Secrets scripts, and one-command local QA",
        badge_color=(15, 118, 110),
        dark=True,
    )

    # Left card: Reconciled Token Ledger
    lx0, ly0, lx1, ly1 = 72, 214, 945, 868
    draw.rounded_rectangle((lx0, ly0, lx1, ly1), radius=18, fill=CARD_DARK, outline=BORDER_DARK, width=2)
    draw.text((lx0 + 32, ly0 + 28), "Exact Reconciled Prior Labs Token Ledger", font=load_font(29, bold=True), fill=TEXT_WHITE)
    rows = [
        ("Smoke Test (<500 synthetic rows)", "12,000"),
        ("AML Day 1 (100k/500k/1M + aborted 4M fit*)", "5,479,874"),
        ("AML Window 2 (4M Full KV + v3.5 100k–1M)", "4,489,382"),
        ("Energy Window 3 (v4 & v3.5 100k–1M, 5Q)", "4,029,675"),
        ("Energy Window 4 (2.86M Full, 35.3k, 5Q)", "2,210,143"),
        ("AML Window 5 (Smart-1M + Dal Pozzolo)", "2,087,231"),
        ("TOTAL USED / 20,000,000 POOL", "18,308,305"),
    ]
    ry = ly0 + 96
    for i, (lbl, tok) in enumerate(rows):
        is_tot = i == len(rows) - 1
        if is_tot:
            draw.line((lx0 + 30, ry - 12, lx1 - 30, ry - 12), fill=ACCENT_CYAN, width=2)
        draw.text((lx0 + 32, ry), lbl, font=load_font(22, bold=is_tot), fill=ACCENT_CYAN if is_tot else (226, 232, 240))
        bb = draw.textbbox((0, 0), tok, font=load_font(22, bold=True, mono=True))
        draw.text((lx1 - 32 - (bb[2] - bb[0]), ry), tok, font=load_font(22, bold=True, mono=True), fill=ACCENT_GREEN if is_tot else TEXT_WHITE)
        ry += 62
    draw.text(
        (lx0 + 32, ly1 - 115),
        "*Day 1 caught live fit(fit_with_cache) billing (~1.0x build cost).\n"
        " Windows 2–5 fixed via fit_preprocessors + save_model() +\n"
        " cache-aware 1.15x circuit-breaker (zero errors thereafter).",
        font=load_font(19, bold=False),
        fill=TEXT_MUTED,
    )

    # Right card: One-Command Reproduction
    rx0, ry0, rx1, ry1 = 975, 214, W - 72, 868
    draw.rounded_rectangle((rx0, ry0, rx1, ry1), radius=18, fill=CARD_DARK, outline=BORDER_DARK, width=2)
    draw.text((rx0 + 32, ry0 + 28), "One-Command Reproducibility", font=load_font(29, bold=True), fill=TEXT_WHITE)

    cmds = [
        ("make reproduce", "Regenerates all 1,000-resample paired CIs & 7 PNGs"),
        ("make dry-run", "Zero-token DuckDB -> 4M KV-cache CLI check"),
        ("make dashboard", "Interactive Streamlit + Plotly explorer"),
        ("make audit-secrets", "Verifies .gitignore & clean Kaggle Secrets scripts"),
    ]
    cy = ry0 + 98
    for cmd, desc in cmds:
        draw.rounded_rectangle((rx0 + 30, cy, rx1 - 30, cy + 88), radius=12, fill=(11, 18, 32), outline=(51, 65, 85), width=1)
        draw.text((rx0 + 52, cy + 16), f"$ {cmd}", font=load_font(25, bold=True, mono=True), fill=ACCENT_GREEN)
        draw.text((rx0 + 52, cy + 52), desc, font=load_font(20, bold=False), fill=TEXT_MUTED)
        cy += 108

    draw.rounded_rectangle((rx0 + 30, ry1 - 122, rx1 - 30, ry1 - 32), radius=12, fill=(20, 83, 45))
    draw.text((rx0 + 54, ry1 - 102), "Hardware Split (Zero Local Heavy Compute)", font=load_font(22, bold=True), fill=TEXT_WHITE)
    draw.text((rx0 + 54, ry1 - 70), "Kaggle Cloud 31.3 GB RAM CPU  ·  Local M2 plotting only", font=load_font(20, bold=False), fill=(187, 247, 208))

    out_path = SLIDES_DIR / "11_closing_repro.png"
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def main() -> None:
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    SLIDES_DIR.mkdir(parents=True)
    raw_dst = STAGING_DIR / "raw_assets"
    raw_dst.mkdir(parents=True)
    for p in sorted(ASSETS_DIR.glob("*.png")):
        shutil.copy2(p, raw_dst / p.name)

    slides = [
        build_title_slide(),
        build_dashboard_overview_slide(),
        build_chart_slide(
            "aml_scaling_curve.png",
            "DATASET 1  ·  IBM AML (4M ROWS)",
            "TabPFN-4 Shatters the 1M-Row Ceiling (+0.1997 PR-AUC vs. v3.5)",
            "Zero-tuning TabPFN-4 reaches 0.6364 PR-AUC at 4M (3.29× engineered 4M LightGBM, p = 0.002)",
            "03_aml_scaling.png",
            ACCENT_BLUE,
        ),
        build_chart_slide(
            "aml_alerts_operational.png",
            "DATASET 1  ·  OPERATIONAL IMPACT",
            "54.7% Fewer False Alerts & +56 Small Smurfing Cases Caught",
            "Alerts@90% Recall drops 986.9 -> 447.2/10k; Case Recall @ 1% climbs 64.7% -> 71.2% from 1M to 4M",
            "04_aml_operational.png",
            ACCENT_BLUE,
        ),
        build_chart_slide(
            "aml_smart1m_vs_full4m.png",
            "TRACK 3  ·  SMART-1M VS. FULL 4M",
            "Dal Pozzolo Cuts ECE 5.5× — Yet Full 4M Still Wins Decisively",
            "Retaining 100% of frauds at 1M reaches 0.5466 PR-AUC; Full 4M adds +0.0899 PR-AUC (p = 0.002)",
            "05_aml_smart1m.png",
            ACCENT_TEAL,
        ),
        build_chart_slide(
            "energy_scaling_curve.png",
            "DATASET 2  ·  LONDON ENERGY (2.86M ROWS)",
            "Single-Pass 2.86M Energy Forecast: 1.9700 kWh MAE (p = 0.002)",
            "Beats TabPFN-3.5 (1M) and 3-seed + 5Q LightGBM (2.86M) in 287.3s wall time (14.1× faster)",
            "06_energy_scaling.png",
            ACCENT_TEAL,
        ),
        build_chart_slide(
            "energy_crps_speedup.png",
            "DATASET 2  ·  PROBABILISTIC 5Q PARITY",
            "Lowest CRPS (1.3860) Without 5 Separate Quantile Training Runs",
            "Exact [0.1, 0.25, 0.5, 0.75, 0.9] quantiles returned in one call (9.2× faster than v3.5 @ 1M)",
            "07_energy_crps.png",
            ACCENT_TEAL,
        ),
        build_chart_slide(
            "energy_cold_snap_peak.png",
            "DATASET 2  ·  COLD-SNAP & PEAK GRID",
            "Best Unbiased Accuracy on Coldest Winter Days & Grid Peaks",
            "Coldest-decile (<=2.03°C) error falls to 2.14%; full-grid 3-coldest-day peak error hits 3.06%",
            "08_energy_coldsnap.png",
            ACCENT_TEAL,
        ),
        build_chart_slide(
            "aml_kv_cache_latency.png",
            "TRACK 2  ·  PERSISTED 4M KV-CACHE",
            "7.17s Server / 9.37s Wall Scoring Against 4 Million Rows",
            "110× faster server predict than TabPFN-3.5 on 1M rows — zero refit, 894-byte model pointer",
            "09_aml_kv_latency.png",
            ACCENT_GREEN,
        ),
        build_terminal_slide(),
        build_closing_slide(),
    ]

    meta = {
        "title": "TabPFN-4 Video Assets",
        "id": "avioon/tabpfn4-video-assets",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (STAGING_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    total_bytes = sum(p.stat().st_size for p in STAGING_DIR.rglob("*") if p.is_file())
    print(f"Generated {len(slides)} crisp 1920x1080 slides + {len(list(raw_dst.glob('*.png')))} raw charts.")
    print(f"Total dataset staging size: {total_bytes / (1024 * 1024):.2f} MB (strictly private)")


if __name__ == "__main__":
    main()
