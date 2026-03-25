"""
Dubbing Evaluation Module.

Metrics
───────
Timing       — % segments fitted naturally / compressed / over-compressed (>1.5x)
DNSMOS MOS   — perceptual audio naturalness (Microsoft's non-intrusive MOS predictor)
Translation  — accuracy + fluency scored by Groq (no reference needed)
               Same single-call batched approach as sub_eval — minimal tokens
"""

import os
import sys
import wave
import tempfile
import subprocess
from typing import Optional


# ── Timing evaluation ──────────────────────────────────────────────────────────

def compute_dub_timing(segments: list[dict], video_duration: float) -> dict:
    """
    Classify each segment as fitted / compressed / over-compressed / silent.

    Uses tts_duration field if present, otherwise assumes segment fit.
    """
    total = len(segments)
    if total == 0:
        return {"error": "No segments to evaluate"}

    fitted = compressed = over_compressed = silent = assumed_fitted = 0

    for i, seg in enumerate(segments):
        slot_end = segments[i + 1]["start"] if i + \
            1 < total else video_duration
        slot_dur = max(0.01, slot_end - seg["start"])
        tts_dur = seg.get("tts_duration")

        # If tts_duration was not recorded, treat as fitted using slot duration.
        if tts_dur is None:
            tts_dur = slot_dur
            assumed_fitted += 1

        if tts_dur <= 0:
            silent += 1
        elif tts_dur <= slot_dur:
            fitted += 1
        elif tts_dur / slot_dur <= 1.5:
            compressed += 1
        else:
            over_compressed += 1

    def pct(n): return round(n / total * 100, 1)

    over_pct = pct(over_compressed)
    return {
        "total_segments":      total,
        "fitted_pct":          pct(fitted),
        "compressed_pct":      pct(compressed),
        "over_compressed_pct": over_pct,
        "silent_pct":          pct(silent),
        "assumed_fitted_pct":  pct(assumed_fitted),
        "naturalness_rate":    pct(fitted + compressed),
        "interpretation":      ("Excellent" if over_pct < 5 else
                                "Good" if over_pct < 15 else
                                "Acceptable" if over_pct < 30 else "Poor"),
    }


# ── DNSMOS naturalness ─────────────────────────────────────────────────────────

def compute_dnsmos(audio_path: str) -> dict:
    """
    Non-intrusive MOS prediction using Microsoft DNSMOS.
    Requires: pip install speechmos
    """
    if not os.path.exists(audio_path):
        return {"error": f"Audio not found: {audio_path}"}
    try:
        from speechmos import dnsmos
    except ImportError as e:
        return {
            "error": (
                f"speechmos not available in backend interpreter ({sys.executable}). "
                f"Install in this env: {sys.executable} -m pip install speechmos. "
                "If already installed, restart the backend process. "
                f"Import error: {e}"
            )
        }

    score_path = audio_path
    tmp_16k = None
    try:
        with wave.open(audio_path, "rb") as wf:
            sr = wf.getframerate()

        # DNSMOS expects 16kHz mono WAV input.
        if sr != 16000:
            from imageio_ffmpeg import get_ffmpeg_exe
            tmp_16k = tempfile.mktemp(suffix="_16k.wav")
            subprocess.run(
                [
                    get_ffmpeg_exe(),
                    "-y",
                    "-i",
                    audio_path,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    tmp_16k,
                ],
                capture_output=True,
                check=True,
            )
            score_path = tmp_16k
            sr = 16000

        result = dnsmos.run(score_path, sr=sr)
        ovrl = round(result["ovrl_mos"], 3)
        return {
            "ovrl_mos":       ovrl,
            "sig_mos":        round(result["sig_mos"], 3),
            "bak_mos":        round(result["bak_mos"], 3),
            "interpretation": ("Excellent (>=4.0)" if ovrl >= 4.0 else
                               "Good (3.5-4.0)" if ovrl >= 3.5 else
                               "Acceptable (3.0-3.5)" if ovrl >= 3.0 else "Poor (<3.0)"),
        }
    except Exception as e:
        return {"error": f"DNSMOS failed: {e}"}
    finally:
        if tmp_16k and os.path.exists(tmp_16k):
            os.remove(tmp_16k)


def _extract_wav_from_mp4(mp4_path: str) -> Optional[str]:
    """Extract mono 24kHz WAV from mp4 into a temp file. Returns path or None."""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        tmp = tempfile.mktemp(suffix=".wav")
        subprocess.run(
            [get_ffmpeg_exe(), "-y", "-i", mp4_path,
             "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", tmp],
            capture_output=True, check=True
        )
        return tmp
    except Exception:
        return None


# ── Orchestrator ───────────────────────────────────────────────────────────────

def evaluate_dubbing(
    segments: list[dict],
    translated_segments: list[dict],
    source_segments: list[dict],
    video_duration: float,
    dubbed_audio_path: str,
    source_language: str,
    target_language: str,
    groq_client=None,
) -> dict:
    """
    Run full dubbing evaluation.

    Parameters
    ----------
    segments            : dubbed segments (may have tts_duration field)
    translated_segments : text-only translated segments (pre-TTS)
    source_segments     : original source language segments (for LLM comparison)
    video_duration      : source video duration in seconds
    dubbed_audio_path   : path to dubbed WAV (pre-merge); falls back to final.mp4
    source_language     : original language (e.g. "en")
    target_language     : dubbed language (e.g. "Chinese")
    groq_client         : Groq client instance (optional — skips translation eval if None)

    Returns
    -------
    {
        "timing":      { total_segments, fitted_pct, ... }
        "naturalness": { ovrl_mos, sig_mos, bak_mos, ... } | { error }
        "translation": { avg_accuracy, avg_fluency, interpretation } | { skipped } | { error }
    }
    """
    report = {"timing": None, "naturalness": None,
              "translation": None, "notes": []}

    # ── Timing ────────────────────────────────────────────────────────────────
    print("Computing dub timing...")
    report["timing"] = compute_dub_timing(segments, video_duration)

    # ── DNSMOS ────────────────────────────────────────────────────────────────
    tmp_wav = None
    audio_path = dubbed_audio_path if os.path.exists(
        dubbed_audio_path) else None

    if not audio_path and os.path.exists("final.mp4"):
        print("Extracting audio from final.mp4 for DNSMOS...")
        tmp_wav = _extract_wav_from_mp4("final.mp4")
        audio_path = tmp_wav

    if audio_path:
        print("Computing DNSMOS...")
        report["naturalness"] = compute_dnsmos(audio_path)
    else:
        report["naturalness"] = {"error": "No audio file available for DNSMOS"}

    if tmp_wav and os.path.exists(tmp_wav):
        os.remove(tmp_wav)

    # ── LLM translation quality (reference-free) ─────────────────────────────
    if groq_client is not None and source_segments and translated_segments:
        from evaluators.sub_evaluator import compute_translation_quality, _align_pairs_by_overlap
        print("Scoring dub translation quality via LLM...")
        report["translation"] = compute_translation_quality(
            source_segments=source_segments,
            translated_segments=translated_segments,
            source_language=source_language,
            target_language=target_language,
            groq_client=groq_client,
        )
    else:
        report["translation"] = {"skipped": "No Groq client or segments available"}

    return report
