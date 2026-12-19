"""Kaggle T4 GPU Video Builder: Kokoro-82M Narration + 1080p 30fps H.264/AAC MP4 Assembly.

Synthesizes sentence-level WAV cues with phonetic pronunciation normalization so Kokoro-82M
pronounces every acronym, decimal, number, and date naturally, while keeping crisp technical
spelling in both the burned-in subtitle bar and exported `walkthrough.srt`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/tabpfn4_video")
TMP_DIR.mkdir(parents=True, exist_ok=True)
SLIDES_CACHE = TMP_DIR / "slides"
SLIDES_CACHE.mkdir(parents=True, exist_ok=True)
AUDIO_DIR = TMP_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
SEG_DIR = TMP_DIR / "segments"
SEG_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR = TMP_DIR / "subs"
SUB_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 30
SAMPLE_RATE = 24000
SCENE_PAUSE_S = 0.35
SENTENCE_PAUSE_S = 0.14
TARGET_MIN_S = 170.0  # 2:50
TARGET_MAX_S = 190.0  # 3:10
TARGET_IDEAL_S = 180.0  # 3:00

VOICE = "am_michael"  # Crisp, authoritative male technical narrator (fallback to af_heart if missing)

# ---------------------------------------------------------------------------
# 6-SCENE STORYBOARD (sentence-level cue sync -> exact slide & subtitle timing)
# Each cue = (slide_filename, display_subtitle_text, kokoro_phonetic_tts_text)
# ---------------------------------------------------------------------------
SCENES: list[dict[str, object]] = [
    {
        "scene_id": 1,
        "title": "Hook & Experimental Setup",
        "cues": [
            (
                "01_title.png",
                "TabPFN-4 scales single-context learning 10×, from 1M to 10M rows — benchmarked on Kaggle Cloud.",
                "Tab P F N four scales tenfold, from one to ten million rows, benchmarked on Kaggle Cloud.",
            ),
            (
                "02_dashboard_overview.png",
                "4M IBM AML transactions & 2.86M London smart meters: zero leakage, vs. TabPFN-3.5 (1M cap) & 3-seed LightGBM.",
                "Four million I B M A M L rows and two point eight six million London smart meters, zero leakage, versus Tab P F N three point five and three seed Light G B M.",
            ),
        ],
    },
    {
        "scene_id": 2,
        "title": "Dataset 1: IBM AML Fraud (4M Rows)",
        "cues": [
            (
                "03_aml_scaling.png",
                "After a 6h embargo and 10k weighted holdout (all 859 frauds), TabPFN-3.5 caps at 1M with 0.4367 PR-AUC.",
                "After a six hour embargo with all eight hundred fifty nine frauds, Tab P F N three point five caps at one million: zero point four four P R A U C.",
            ),
            (
                "03_aml_scaling.png",
                "Zero-tuning TabPFN-4 at 4M hits 0.6364 PR-AUC — 3.29× engineered 4M LightGBM (p = 0.002).",
                "Zero tuning Tab P F N four at four million hits zero point six three six four, three point two nine times engineered Light G B M, p equals zero point zero zero two.",
            ),
            (
                "04_aml_operational.png",
                "Alerts@90% drop to 447.2/10k (-54.7% vs LightGBM), catching 56 more smurfing cases beyond 1M.",
                "Alerts at ninety percent recall drop to four forty seven point two per ten thousand, fifty four point seven percent below Light G B M, catching fifty six more smurfing cases.",
            ),
        ],
    },
    {
        "scene_id": 3,
        "title": "Track 3: Smart-1M vs. Full 4M",
        "cues": [
            (
                "05_aml_smart1m.png",
                "Keeping all 3,556 training frauds up to 1M with Dal Pozzolo recalibration cuts Log-Loss 20.9% (0.00397) and ECE 5.5× (0.00039).",
                "Keeping all three thousand five hundred fifty six frauds up to one million, Dal Pozzolo recalibration cuts log loss twenty point nine percent and E C E five point five times.",
            ),
            (
                "05_aml_smart1m.png",
                "Full 4M beats Smart-1M: +0.0899 PR-AUC and -0.00059 Log-Loss (p = 0.002), +3.03 pp Case Recall@1% (p = 0.010); Alerts@90% (-35.0/10k) is p = 0.174.",
                "Full four million beats smart one million: plus zero point zero eight nine nine P R A U C and minus zero point zero zero zero five nine log loss, p equals zero point zero zero two, plus three point zero three percentage points case recall at one percent, p equals zero point zero one zero. Alerts at ninety percent, down thirty five, is p equals zero point one seven four.",
            ),
        ],
    },
    {
        "scene_id": 4,
        "title": "Dataset 2: London Smart Meters (2.86M Rows)",
        "cues": [
            (
                "06_energy_scaling.png",
                "On 2.86M London smart meters — unseen winter, zero leakage — TabPFN-4 hits 1.9700 kWh MAE and 3.3897 RMSE (p = 0.002).",
                "On two point eight six million London smart meters, unseen winter, zero leakage, Tab P F N four hits one point nine seven M A E and three point three nine R M S E, p equals zero point zero zero two.",
            ),
            (
                "07_energy_crps.png",
                "One pass returns 5 exact quantiles: 1.3860 CRPS, 14.1× faster than 3-seed 5Q LightGBM and 9.2× faster than v3.5 at 1M.",
                "One pass returns five exact quantiles: one point three nine C R P S, fourteen point one times faster than Light G B M and nine point two times faster than three point five.",
            ),
            (
                "08_energy_coldsnap.png",
                "Coldest-decile winter error drops to 2.14% (≤ 2.03°C), with 3.06% error across 15,310 full-grid peak rows.",
                "Coldest decile winter error falls to two point one four percent, with three point zero six percent across fifteen thousand full grid peak rows.",
            ),
        ],
    },
    {
        "scene_id": 5,
        "title": "Track 2: 7.17s KV-Cache & Nightly CLI",
        "cues": [
            (
                "09_aml_kv_latency.png",
                "After an 840s cold 4M fit, our 894-byte KV-cache scores 10k fresh rows in 7.17s server compute (9.37s wall) — 110× faster than v3.5 at 1M.",
                "After an eight forty second cold fit, our eight ninety four byte K V cache scores ten thousand rows in seven point one seven seconds, one hundred ten times faster than three point five.",
            ),
            (
                "10_dryrun_terminal.png",
                "duckpfn_nightly.py stages via DuckDB in 0.14s, checks token cost free, and defaults to dry-run.",
                "Duck P F N nightly stages via Duck D B in zero point one four seconds, checking cost free before dry run.",
            ),
        ],
    },
    {
        "scene_id": 6,
        "title": "Honest Reporting & Reproducibility",
        "cues": [
            (
                "11_closing_repro.png",
                "All 18,308,305 / 20M credits reconciled; cache-build billing guarded by fit_preprocessors and a 1.15× breaker.",
                "All eighteen point three million credits reconciled, guarded by fit preprocessors and a one point one five times breaker.",
            ),
            (
                "11_closing_repro.png",
                "Run make reproduce, make dry-run, and make dashboard — clean Kaggle Secrets scripts ready to publish.",
                "Run make reproduce, make dry run, and make dashboard. Clean Kaggle Secrets scripts are ready to publish.",
            ),
        ],
    },
]


def bootstrap_py312_if_needed() -> None:
    """Kaggle defaults to Python 3.13, while kokoro>=0.9.4 requires Python >=3.10,<3.13.
    Automatically bootstrap a clean Python 3.12 venv via uv (with --seed for spacy/pip)
    and re-exec into it on the same Kaggle T4 GPU.
    """
    if sys.version_info < (3, 13) or os.environ.get("IN_PY312_KOKORO") == "1":
        return
    print(f"=== Bootstrapping Python 3.12 venv for kokoro>=0.9.4 (host is {sys.version.split()[0]}) ===", flush=True)
    if shutil.which("espeak-ng") is None or shutil.which("ffmpeg") is None:
        subprocess.check_call(["apt-get", "update", "-qq"])
        pkgs = [p for p in ("espeak-ng", "ffmpeg") if shutil.which(p) is None]
        if pkgs:
            subprocess.check_call(["apt-get", "install", "-y", "-qq", *pkgs])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv"])
    venv_dir = Path("/tmp/kokoro_py312")
    subprocess.check_call(["uv", "venv", "--seed", "--python", "3.12", str(venv_dir)])
    venv_py = str(venv_dir / "bin" / "python")
    # Install lightweight CPU-only torch==2.6.0 wheel first, then kokoro>=0.9.4 keeping torch==2.6.0+cpu
    subprocess.check_call([
        "uv", "pip", "install", "--python", venv_py,
        "--index-url", "https://download.pytorch.org/whl/cpu",
        "torch==2.6.0",
    ])
    subprocess.check_call([
        "uv", "pip", "install", "--python", venv_py,
        "--extra-index-url", "https://download.pytorch.org/whl/cpu",
        "torch==2.6.0", "kokoro>=0.9.4", "soundfile", "numpy", "pillow",
    ])
    env = {**os.environ, "IN_PY312_KOKORO": "1"}
    print("=== Re-executing inside Python 3.12 Kokoro venv ===", flush=True)
    res = subprocess.run([venv_py, __file__], env=env)
    sys.exit(res.returncode)


def install_deps() -> None:
    print("=== Checking espeak-ng, ffmpeg, kokoro>=0.9.4, soundfile ===", flush=True)
    if shutil.which("espeak-ng") is None or shutil.which("ffmpeg") is None:
        subprocess.check_call(["apt-get", "update", "-qq"])
        pkgs = [p for p in ("espeak-ng", "ffmpeg") if shutil.which(p) is None]
        if pkgs:
            subprocess.check_call(["apt-get", "install", "-y", "-qq", *pkgs])
    try:
        import kokoro  # noqa: F401
        import soundfile  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "kokoro>=0.9.4", "soundfile"]
        )
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
        gpu_str = gpu.stdout.strip() or "none"
    else:
        gpu_str = "none (CPU)"
    print("Python:", sys.version.split()[0], "| GPU:", gpu_str, flush=True)
    ff = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    print("ffmpeg:", ff.stdout.splitlines()[0] if ff.stdout else "unknown", flush=True)


def prepare_slides() -> dict[str, Path]:
    """Locate all 11 slide PNGs under /kaggle/input (auto-extracting zip if Kaggle kept it zipped)."""
    input_root = Path("/kaggle/input")
    for zpath in input_root.rglob("*.zip"):
        if "slides" in zpath.name.lower():
            print(f"Extracting {zpath} -> {SLIDES_CACHE}", flush=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(SLIDES_CACHE)

    found: dict[str, Path] = {}
    needed = sorted({c[0] for sc in SCENES for c in sc["cues"]})
    for name in needed:
        matches = list(SLIDES_CACHE.rglob(name)) + list(input_root.rglob(name))
        if not matches:
            raise FileNotFoundError(f"Slide PNG '{name}' not found in /kaggle/input or {SLIDES_CACHE}")
        found[name] = matches[0]
    print(f"Located all {len(found)} 1920x1080 slides.", flush=True)
    return found


def find_sub_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def render_subtitle_overlay(text: str, out_png: Path) -> Path:
    """Create a crisp 1920x1080 RGBA transparent plate with a centered bottom subtitle pill."""
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = find_sub_font(28)
    wrapped = textwrap.wrap(text, width=92)
    if len(wrapped) > 2:
        font = find_sub_font(25)
        wrapped = textwrap.wrap(text, width=106)
    line_h = int(font.size * 1.32)
    widths = [draw.textbbox((0, 0), ln, font=font)[2] for ln in wrapped]
    box_w = min(W - 120, max(widths) + 64)
    box_h = len(wrapped) * line_h + 26
    x0 = (W - box_w) // 2
    y1 = H - 24
    y0 = y1 - box_h
    draw.rounded_rectangle((x0, y0, x0 + box_w, y1), radius=14, fill=(9, 14, 26, 224), outline=(59, 130, 246, 110), width=2)
    cy = y0 + 13
    for ln, lw in zip(wrapped, widths):
        lx = (W - lw) // 2
        # Subtle shadow + bright crisp text
        draw.text((lx + 1, cy + 1), ln, font=font, fill=(0, 0, 0, 180))
        draw.text((lx, cy), ln, font=font, fill=(248, 250, 252, 255))
        cy += line_h
    overlay.save(out_png, format="PNG")
    return out_png


def synth_all_cues(pipeline: object, voice: str, speed: float) -> tuple[list[dict[str, object]], float]:
    """Synthesize every cue WAV with Kokoro-82M and return timing plan + total duration."""
    cue_records: list[dict[str, object]] = []
    total_speech_s = 0.0
    total_pause_s = 0.0
    t_cursor = 0.0

    for sc_idx, sc in enumerate(SCENES):
        cues = sc["cues"]
        for c_idx, (slide_name, disp_text, tts_text) in enumerate(cues):
            chunks = []
            for _gs, _ps, audio in pipeline(tts_text, voice=voice, speed=speed, split_pattern=r"\n+"):
                if audio is None:
                    continue
                arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
                chunks.append(arr.astype(np.float32).reshape(-1))
            if not chunks:
                raise RuntimeError(f"Kokoro produced empty audio for scene {sc['scene_id']} cue {c_idx}")
            wav = np.concatenate(chunks)
            # Soft trim leading/trailing dead air while preserving natural tails
            peak = float(np.max(np.abs(wav))) or 1.0
            wav = wav / max(peak / 0.90, 1.0)  # peak-normalize cleanly to -0.9 dBFS
            speech_dur = len(wav) / SAMPLE_RATE

            # Pause after cue: 0.35s between scenes, 0.14s between sentences within a scene
            is_last_cue_in_scene = (c_idx == len(cues) - 1)
            is_last_scene = (sc_idx == len(SCENES) - 1)
            if is_last_scene and is_last_cue_in_scene:
                pause_s = 0.65  # clean closing tail
            elif is_last_cue_in_scene:
                pause_s = SCENE_PAUSE_S
            else:
                pause_s = SENTENCE_PAUSE_S

            padded = np.concatenate([wav, np.zeros(int(round(pause_s * SAMPLE_RATE)), dtype=np.float32)])
            seg_dur = len(padded) / SAMPLE_RATE

            cue_records.append({
                "scene_id": sc["scene_id"],
                "scene_title": sc["title"],
                "cue_idx": c_idx,
                "slide_name": slide_name,
                "display_text": disp_text,
                "tts_text": tts_text,
                "wav_array": padded,
                "speech_s": round(speech_dur, 4),
                "pause_s": round(pause_s, 4),
                "start_s": round(t_cursor, 4),
                "end_s": round(t_cursor + seg_dur, 4),
                "sub_end_s": round(t_cursor + speech_dur + min(pause_s, 0.18), 4),
                "seg_dur_s": round(seg_dur, 4),
            })
            total_speech_s += speech_dur
            total_pause_s += pause_s
            t_cursor += seg_dur

    return cue_records, t_cursor


def fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    hh = ms // 3_600_000
    ms %= 3_600_000
    mm = ms // 60_000
    ms %= 60_000
    ss = ms // 1000
    ms %= 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def build_segments_and_concat(cue_records: list[dict[str, object]], slide_paths: dict[str, Path], full_audio_wav: Path) -> Path:
    """Render each cue as a jitter-free 1080p 30fps clip with subtle zoom & crisp RGBA subtitle overlay."""
    seg_list_file = TMP_DIR / "concat_list.txt"
    seg_paths: list[Path] = []

    for i, rec in enumerate(cue_records):
        seg_mp4 = SEG_DIR / f"seg_{i:02d}.mp4"
        sub_png = SUB_DIR / f"sub_{i:02d}.png"
        render_subtitle_overlay(str(rec["display_text"]), sub_png)

        slide_png = slide_paths[str(rec["slide_name"])]
        dur = float(rec["seg_dur_s"])
        n_frames = max(1, int(round(dur * FPS)))

        # Determine fade-in/out when transitioning between DIFFERENT slides
        prev_slide = cue_records[i - 1]["slide_name"] if i > 0 else None
        next_slide = cue_records[i + 1]["slide_name"] if i + 1 < len(cue_records) else None
        fade_filters = []
        if prev_slide != rec["slide_name"]:
            fade_filters.append("fade=t=in:st=0:d=0.22")
        if next_slide != rec["slide_name"] and dur > 0.4:
            fade_filters.append(f"fade=t=out:st={dur - 0.22:.3f}:d=0.22")
        fade_chain = ("," + ",".join(fade_filters)) if fade_filters else ""

        # Single-image input (NO -loop 1!) so zoompan generates EXACTLY n_frames fast & smoothly.
        # Bottom subtitle overlay holds rock-steady via eof_action=repeat (zero text wobble!).
        fc = (
            f"[0:v]scale=2048:1152,zoompan=z='1.0+0.022*(on/{max(n_frames, 1)})':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n_frames}:s={W}x{H}:fps={FPS}"
            f"{fade_chain}[bg];"
            f"[bg][1:v]overlay=0:0:eof_action=repeat:format=auto,format=yuv420p[outv]"
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(slide_png),
            "-i", str(sub_png),
            "-filter_complex", fc,
            "-map", "[outv]",
            "-frames:v", str(n_frames),
            "-r", str(FPS),
            "-c:v", "libx264", "-preset", "fast", "-threads", "4", "-crf", "18",
            "-pix_fmt", "yuv420p",
            str(seg_mp4),
        ]
        subprocess.check_call(cmd)
        seg_paths.append(seg_mp4)
        print(f"  Rendered {seg_mp4.name} | {dur:.2f}s | {rec['slide_name']}", flush=True)

    # Concatenate video segments losslessly and mux exact continuous master WAV audio
    seg_list_file.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_paths) + "\n")
    out_mp4 = WORK_DIR / "walkthrough_1080p.mp4"
    mux_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(seg_list_file),
        "-i", str(full_audio_wav),
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-shortest",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.check_call(mux_cmd)
    return out_mp4


def main() -> None:
    bootstrap_py312_if_needed()
    t0 = time.perf_counter()
    install_deps()
    import soundfile as sf
    import torch
    from kokoro import KPipeline

    slide_paths = prepare_slides()
    device = "cpu"
    print(f"Loading Kokoro-82M KPipeline(lang_code='a') on device={device} ...", flush=True)
    try:
        pipeline = KPipeline(lang_code="a", device=device)
    except TypeError:
        pipeline = KPipeline(lang_code="a")

    chosen_voice = VOICE
    speed = 1.03
    try:
        cue_records, total_dur = synth_all_cues(pipeline, chosen_voice, speed)
    except Exception as exc:
        print(f"Voice '{chosen_voice}' failed ({exc}); falling back to 'af_heart'", flush=True)
        chosen_voice = "af_heart"
        cue_records, total_dur = synth_all_cues(pipeline, chosen_voice, speed)

    print(f"Initial pass: voice={chosen_voice}, speed={speed:.3f}, duration={total_dur:.2f}s", flush=True)

    # Auto-calibrate speech speed if outside [2:50, 3:10], strictly capped at 1.08x
    if total_dur < TARGET_MIN_S or total_dur > TARGET_MAX_S:
        total_pauses = sum(float(r["pause_s"]) for r in cue_records)
        raw_speech = total_dur - total_pauses
        target_speech = TARGET_IDEAL_S - total_pauses
        new_speed = float(np.clip(speed * (raw_speech / target_speech), 0.96, 1.08))
        print(f"Adjusting speed {speed:.3f} -> {new_speed:.3f} to hit ~{TARGET_IDEAL_S:.0f}s target...", flush=True)
        speed = new_speed
        cue_records, total_dur = synth_all_cues(pipeline, chosen_voice, speed)
        print(f"Calibrated pass: speed={speed:.3f}, duration={total_dur:.2f}s", flush=True)

    # Concatenate master WAV
    master_wav_data = np.concatenate([r["wav_array"] for r in cue_records])
    master_wav = AUDIO_DIR / "master_narration.wav"
    sf.write(str(master_wav), master_wav_data, SAMPLE_RATE, subtype="PCM_16")
    print(f"Saved master WAV: {len(master_wav_data) / SAMPLE_RATE:.2f}s @ {SAMPLE_RATE} Hz", flush=True)

    # Export clean technical SRT subtitle file
    srt_lines = []
    for idx, rec in enumerate(cue_records, start=1):
        srt_lines.append(
            f"{idx}\n{fmt_srt_time(float(rec['start_s']))} --> {fmt_srt_time(float(rec['sub_end_s']))}\n{rec['display_text']}\n"
        )
    srt_path = WORK_DIR / "walkthrough.srt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Assemble 1080p 30fps MP4
    print("=== Assembling 1920x1080 30fps H.264/AAC MP4 ===", flush=True)
    out_mp4 = build_segments_and_concat(cue_records, slide_paths, master_wav)

    # Probe exact encoded metadata via ffprobe
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(out_mp4)],
        capture_output=True, text=True, check=True,
    )
    probe_json = json.loads(probe.stdout)
    v_stream = next(s for s in probe_json["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in probe_json["streams"] if s["codec_type"] == "audio")
    final_dur = float(probe_json["format"]["duration"])
    file_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)

    # Build scene timestamp summary
    scene_timestamps = []
    for sc in SCENES:
        sid = sc["scene_id"]
        recs = [r for r in cue_records if r["scene_id"] == sid]
        scene_timestamps.append({
            "scene_id": sid,
            "title": sc["title"],
            "start_s": round(float(recs[0]["start_s"]), 2),
            "end_s": round(float(recs[-1]["end_s"]), 2),
            "duration_s": round(float(recs[-1]["end_s"]) - float(recs[0]["start_s"]), 2),
            "slides": list(dict.fromkeys(str(r["slide_name"]) for r in recs)),
        })

    summary = {
        "output_file": out_mp4.name,
        "duration_s": round(final_dur, 2),
        "duration_mmss": f"{int(final_dur // 60)}:{int(round(final_dur % 60)):02d}",
        "in_target_window_165_195s": 165.0 <= final_dur <= 195.0,
        "file_size_mb": file_mb,
        "resolution": f"{v_stream['width']}x{v_stream['height']}",
        "fps": v_stream.get("r_frame_rate"),
        "video_codec": v_stream.get("codec_name"),
        "audio_codec": a_stream.get("codec_name"),
        "audio_sample_rate": a_stream.get("sample_rate"),
        "tts_model": "Kokoro-82M (kokoro>=0.9.4)",
        "tts_voice": chosen_voice,
        "tts_speed": round(speed, 3),
        "device": device,
        "scene_pause_s": SCENE_PAUSE_S,
        "sentence_pause_s": SENTENCE_PAUSE_S,
        "total_cues": len(cue_records),
        "build_wall_s": round(time.perf_counter() - t0, 1),
        "scenes": scene_timestamps,
    }
    (WORK_DIR / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== VIDEO RENDER COMPLETE ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
