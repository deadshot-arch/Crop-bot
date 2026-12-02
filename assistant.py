"""Grounded chat assistant (no hallucination by design).

It answers ONLY with text found in trusted documents in docs/knowledge/*.md
(add ICAR / agriculture university PDFs converted to .md or .txt there).
If nothing relevant is found, it says so instead of guessing.

This is simple keyword retrieval. Later you can swap it for embeddings and an
LLM that is only allowed to rephrase the retrieved passages.
"""
from __future__ import annotations

import re
from pathlib import Path

KNOWLEDGE_DIR = Path("docs/knowledge")
STOP = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "and", "or", "for", "what",
    "how", "why", "do", "does", "my", "i", "it", "this", "that", "with", "can", "be",
}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


def _passages(folder: Path):
    for f in sorted(list(folder.glob("*.md")) + list(folder.glob("*.txt"))):
        if f.name.lower() == "readme.md":
            continue
        for para in re.split(r"\n\s*\n", f.read_text(encoding="utf-8")):
            para = para.strip()
            if len(para) > 40:
                yield f.name, para


def ask(question: str, folder: Path = KNOWLEDGE_DIR, min_overlap: int = 2) -> str:
    q = _words(question)
    best_score, best = 0, None
    for source, para in _passages(folder):
        score = len(q & _words(para))
        if score > best_score:
            best_score, best = score, (source, para)
    if best is None or best_score < min_overlap:
        return "I don't know. This is not in my trusted documents. Please ask an agriculture expert."
    source, para = best
    return f"{para}\n\n(Source: {source})"
