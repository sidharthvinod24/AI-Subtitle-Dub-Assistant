"""
Subtitle Evaluation Module.

Metrics
───────
WER              — transcription accuracy vs YouTube CC reference
Timing accuracy  — mean timestamp offset + % within 500ms
Translation LLM  — accuracy + fluency scored by Groq (no reference needed)
                   Single batched call: all segments scored at once as JSON array
                   Returns avg_accuracy and avg_fluency (1–5 each)

Reference acquisition
─────────────────────
YouTube mode : yt-dlp downloads manual CC first, auto-generated fallback
Local file   : WER + timing skipped (no URL); translation LLM still works
"""

import os
import json
import time
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
from srt_utils import parse_srt as _parse_srt_shared


# ── Reference download ─────────────────────────────────────────────────────────

def download_reference_subs(url: str, lang: str, out_dir: str = "TRANSCRIPTION") -> Optional[str]:
    """Download YouTube CC — manual first, auto-generated fallback. Returns .srt path or None."""
    os.makedirs(out_dir, exist_ok=True)
    yt_lang = lang.replace("-", "_")

    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "ref")

        def _run(flags: list) -> Optional[str]:
            subprocess.run(
                ["yt-dlp", "--skip-download", "--sub-lang", yt_lang,
                 "--convert-subs", "srt", "--output", base] + flags + [url],
                capture_output=True
            )
            srts = list(Path(tmp).glob("*.srt"))
            if srts:
                dest = os.path.join(out_dir, f"ref_{lang}.srt")
                srts[0].rename(dest)
                return dest
            return None

        path = _run(["--write-sub"]) or _run(["--write-auto-sub"])
        if path:
            print(f"Reference CC downloaded ({lang}): {path}")
        return path


# ── SRT / JSON parsing ─────────────────────────────────────────────────────────

def parse_srt(srt_path: str) -> list[dict]:
    """Backward-compatible wrapper around shared parser."""
    return _parse_srt_shared(srt_path)


def load_hypothesis_segments(base_name: str, translated: bool) -> list[dict]:
    """Load pipeline output — translated SRT if available, else original SRT, else JSON."""
    suffixes = ["_translated.srt", ".srt"] if translated else [".srt"]
    for s in suffixes:
        p = f"TRANSCRIPTION/{base_name}{s}"
        if os.path.exists(p):
            return parse_srt(p)
    p = f"TRANSCRIPTION/{base_name}.json"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return [{"start": s["start"], "end": s["end"], "text": s["text"]}
                for s in data.get("segments", [])]
    return []


# ── WER ────────────────────────────────────────────────────────────────────────

def compute_wer(reference: list[dict], hypothesis: list[dict]) -> dict:
    """Document-level WER using jiwer."""
    try:
        from jiwer import wer as jwer, transforms as tr
    except ImportError:
        return {"error": "pip install jiwer"}

    norm = tr.Compose([tr.ToLowerCase(), tr.RemovePunctuation(),
                       tr.Strip(), tr.ReduceToListOfListOfWords()])
    ref = " ".join(s["text"] for s in reference)
    hyp = " ".join(s["text"] for s in hypothesis)
    if not ref.strip() or not hyp.strip():
        return {"error": "Empty transcript"}

    score = jwer(ref, hyp, reference_transform=norm, hypothesis_transform=norm)
    return {
        "wer":            round(score, 4),
        "wer_pct":        round(score * 100, 2),
        "interpretation": ("Excellent (<5%)" if score < 0.05 else
                           "Good (5-10%)" if score < 0.10 else
                           "Acceptable (10-20%)" if score < 0.20 else "Poor (>20%)"),
    }


# ── Timing accuracy ────────────────────────────────────────────────────────────

def _align_pairs_by_overlap(left: list[dict], right: list[dict], max_scan: int = 8) -> list[tuple[dict, dict]]:
    """Align two segment lists by timestamp overlap, preserving order."""
    if not left or not right:
        return []

    pairs = []
    j = 0

    for seg in left:
        l_start = float(seg.get("start", 0.0))
        l_end = float(seg.get("end", l_start))
        if l_end < l_start:
            l_end = l_start

        while j < len(right) and float(right[j].get("end", 0.0)) < l_start:
            j += 1

        best_idx = None
        best_overlap = 0.0
        k = j
        scan_limit = min(len(right), j + max_scan)

        while k < scan_limit:
            r_start = float(right[k].get("start", 0.0))
            r_end = float(right[k].get("end", r_start))
            overlap = max(0.0, min(l_end, r_end) - max(l_start, r_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = k
            if r_start > l_end:
                break
            k += 1

        if best_idx is not None and best_overlap > 0.0:
            pairs.append((seg, right[best_idx]))
            j = best_idx

    return pairs


def compute_timing_accuracy(reference: list[dict], hypothesis: list[dict]) -> dict:
    """Mean start-time offset + % within 500ms / 1s."""
    if not reference or not hypothesis:
        return {"error": "Empty segments"}

    # Align by overlap so mismatched/missing rows do not skew timing metrics.
    pairs = _align_pairs_by_overlap(hypothesis, reference)
    if not pairs:
        return {"error": "No overlapping segments for timing comparison"}

    offsets = [abs(h["start"] - r["start"]) for h, r in pairs]
    n = len(offsets)
    return {
        "mean_offset_seconds": round(sum(offsets) / n, 3),
        "pct_within_500ms":    round(sum(1 for o in offsets if o < 0.5) / n * 100, 1),
        "pct_within_1s":       round(sum(1 for o in offsets if o < 1.0) / n * 100, 1),
        "segments_compared":   n,
    }


# ── LLM translation quality ────────────────────────────────────────────────────

_MAX_PAIRS = 40  # ~600 input tokens at 15 tokens/pair — safe for one call


def compute_translation_quality(
    source_segments: list[dict],
    translated_segments: list[dict],
    source_language: str,
    target_language: str,
    groq_client,
) -> dict:
    """
    Score translation quality — single batched Groq call, minimal tokens.

    Prompt asks for ONLY a JSON array of [accuracy, fluency] pairs (1-5 ints).
    No explanations. max_tokens is set to exactly what the array needs.

    Token budget at 40 pairs:
      Input  : system (~40 tokens) + 40 lines (~15 tokens each) = ~640 tokens
      Output : 40 x "[4,5]," = ~200 tokens max
    """
    # Align source/translated text by timestamps to avoid index drift.
    pairs = _align_pairs_by_overlap(
        source_segments, translated_segments)[:_MAX_PAIRS]
    if not pairs:
        return {"error": "No segments to evaluate"}

    lines = "\n".join(
        f"{i+1}. {p[0]['text'][:100]}|{p[1]['text'][:100]}"
        for i, p in enumerate(pairs)
    )

    system = (
        f"Score {source_language}->{target_language} subtitle translations. "
        f"Output ONLY a JSON array of exactly {len(pairs)} pairs: [[acc,flu],...] "
        "acc=accuracy 1-5 flu=fluency 1-5. No text."
    )

    for attempt in range(3):
        try:
            resp = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": lines},
                ],
                temperature=0.0,
                max_tokens=len(pairs) * 10 + 10,  # [a,b] per pair + brackets
            )
            raw = resp.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            scores = json.loads(raw.strip())

            if not isinstance(scores, list) or not scores:
                raise ValueError("Bad format")

            acc_vals, flu_vals = [], []
            for item in scores:
                if isinstance(item, list) and len(item) >= 2:
                    acc_vals.append(float(item[0]))
                    flu_vals.append(float(item[1]))

            if not acc_vals:
                raise ValueError("No scores extracted")

            avg_acc = round(sum(acc_vals) / len(acc_vals), 2)
            avg_flu = round(sum(flu_vals) / len(flu_vals), 2)

            return {
                "avg_accuracy":   avg_acc,
                "avg_fluency":    avg_flu,
                "pairs_scored":   len(acc_vals),
                "interpretation": ("Excellent" if (avg_acc + avg_flu) / 2 >= 4.5 else
                                   "Good" if (avg_acc + avg_flu) / 2 >= 3.5 else
                                   "Acceptable" if (avg_acc + avg_flu) / 2 >= 2.5 else "Poor"),
            }

        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                return {"error": f"LLM scoring failed: {e}"}

    return {"error": "LLM scoring failed after retries"}


# ── Orchestrator ───────────────────────────────────────────────────────────────

def evaluate_subtitles(
    base_name: str,
    url: Optional[str],
    source_language: str,
    desired_language: str,
    groq_client=None,
) -> dict:
    """
    Run full subtitle evaluation.

    Returns
    -------
    {
        "transcription": { wer, wer_pct, interpretation } | { error }
        "timing":        { mean_offset_seconds, pct_within_500ms, ... } | { error }
        "translation":   { avg_accuracy, avg_fluency, interpretation } | { skipped } | { error }
        "reference_type": "manual_cc" | "auto_generated" | "unavailable" | "local_file"
        "notes": [str, ...]
    }
    """
    def _norm_lang(v: str) -> str:
        if not v:
            return ""
        s = str(v).strip().lower().replace("_", "-")
        if "-" in s:
            s = s.split("-", 1)[0]
        mapping = {
            "english": "en", "spanish": "es", "french": "fr", "german": "de",
            "japanese": "ja", "chinese": "zh", "korean": "ko", "arabic": "ar",
            "hindi": "hi", "italian": "it", "portuguese": "pt", "brazilian portuguese": "pt",
        }
        return mapping.get(s, s[:2])

    report = {
        "metadata": None,
        "transcription": None,
        "timing": None,
        "translation": None,
        "reference_type": "unavailable",
        "notes": [],
    }

    json_path = f"TRANSCRIPTION/{base_name}.json"
    if not os.path.exists(json_path):
        report["metadata"] = {"error": f"Transcript JSON not found: {json_path}"}
        return report

    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        report["metadata"] = {"error": f"Failed to load transcript JSON: {e}"}
        return report

    segments = data.get("segments", [])
    detected = data.get("language") or source_language or "unknown"
    desired = desired_language or "unknown"
    confidence = data.get("language_probability")
    duration = data.get("duration")
    translation_applied = _norm_lang(detected) != _norm_lang(desired)

    report["metadata"] = {
        "base_name": base_name,
        "detected_language": detected,
        "desired_language": desired,
        "language_confidence_pct": confidence,
        "segment_count": len(segments),
        "duration_seconds": duration,
        "translation_applied": translation_applied,
    }

    # ── WER + timing (YouTube only — needs CC reference) ──────────────────────
    if url:
        src_lang_code = _norm_lang(detected or source_language)
        ref_path = download_reference_subs(url, src_lang_code)
        if ref_path:
            report["reference_type"] = "manual_cc" if "auto" not in ref_path else "auto_generated"
            reference = parse_srt(ref_path)
            hypothesis = load_hypothesis_segments(base_name, translated=False)
            print("Computing WER...")
            report["transcription"] = compute_wer(reference, hypothesis)
            print("Computing timing accuracy...")
            report["timing"] = compute_timing_accuracy(reference, hypothesis)
        else:
            report["notes"].append("No YouTube CC found — WER and timing skipped.")
            report["transcription"] = {"skipped": "No reference CC available"}
            report["timing"] = {"skipped": "No reference CC available"}
    else:
        report["notes"].append("Local file — WER and timing skipped (no URL).")
        report["transcription"] = {"skipped": "No URL provided"}
        report["timing"] = {"skipped": "No URL provided"}

    # ── LLM translation quality (reference-free) ──────────────────────────────
    if translation_applied and groq_client is not None:
        source_segs = load_hypothesis_segments(base_name, translated=False)
        translated_segs = load_hypothesis_segments(base_name, translated=True)
        if source_segs and translated_segs:
            print("Scoring translation quality via LLM...")
            report["translation"] = compute_translation_quality(
                source_segments=source_segs,
                translated_segments=translated_segs,
                source_language=detected,
                target_language=desired,
                groq_client=groq_client,
            )
        else:
            report["translation"] = {"skipped": "Could not load segments"}
    elif not translation_applied:
        report["translation"] = {"skipped": "No translation applied (same language)"}
    else:
        report["translation"] = {"skipped": "No Groq client available"}

    return report
