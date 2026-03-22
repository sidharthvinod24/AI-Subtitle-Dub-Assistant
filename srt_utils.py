"""Shared SRT parsing helpers."""

from __future__ import annotations

import re
from pathlib import Path


def parse_srt(srt_path: str | Path) -> list[dict]:
    """Parse an SRT file into [{start, end, text}] rows."""
    with open(srt_path, encoding="utf-8") as f:
        content = f.read()

    pattern = re.compile(
        r"\d+\s*\n(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*\n"
        r"(.*?)(?=\n\s*\n\d+\s*\n|\Z)",
        re.DOTALL,
    )

    def ts(t: str) -> float:
        t = t.replace(",", ".")
        h, m, rest = t.split(":")
        s, ms = rest.split(".")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

    rows = []
    for m in pattern.finditer(content):
        text = re.sub(r"<[^>]+>", "", m.group(3).replace("\n", " ")).strip()
        if text:
            rows.append({"start": ts(m.group(1)),
                        "end": ts(m.group(2)), "text": text})
    return rows
