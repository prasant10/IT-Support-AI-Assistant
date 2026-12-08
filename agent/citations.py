"""Helpers for source citations.

knowledge_search returns, next to the text the model reads, an *artifact*: the list of articles it
retrieved (ref_id, title, source file, page). Everything here works from that artifact, so the
citations shown to the user are verified against what was really retrieved - not what the model says.
"""
import re

from langchain_core.messages import ToolMessage

# Shapes of citation IDs we generate: KB-EML-004 (PDF articles) and VPN-02 (Markdown sections).
_CITATION_SHAPE = re.compile(r"\[((?:KB|[A-Z]{2,10})-(?:[A-Z]{2,5}-)?\d{2,3})\]")


def turn_messages(messages: list) -> list:
    """Messages produced since the user's latest message (the current turn)."""
    for i in range(len(messages) - 1, -1, -1):
        if getattr(messages[i], "type", "") == "human":
            return list(messages[i + 1:])
    return list(messages)


def collect_turn_sources(turn: list) -> list[dict]:
    """Articles retrieved by knowledge_search in this turn, de-duplicated, best score first."""
    best: dict[str, dict] = {}
    for m in turn:
        if isinstance(m, ToolMessage) and getattr(m, "name", None) == "knowledge_search":
            for s in (getattr(m, "artifact", None) or []):
                if isinstance(s, dict) and s.get("ref_id"):
                    old = best.get(s["ref_id"])
                    if old is None or s.get("score", 0) > old.get("score", 0):
                        best[s["ref_id"]] = s
    return sorted(best.values(), key=lambda s: s.get("score", 0), reverse=True)


def extract_citation_ids(text: str, allowed: set[str] | None = None) -> list[str]:
    """IDs cited in `text`, in order of appearance, without duplicates."""
    found: list[tuple[int, str]] = [(m.start(), m.group(1)) for m in _CITATION_SHAPE.finditer(text or "")]
    for ref in (allowed or set()):  # also recognise generic IDs such as [MyDoc-p3]
        for m in re.finditer(re.escape(f"[{ref}]"), text or ""):
            found.append((m.start(), ref))
    ordered, seen = [], set()
    for _pos, ref in sorted(found):
        if ref not in seen:
            seen.add(ref)
            ordered.append(ref)
    return ordered


def sanitize_citations(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Remove citations that were not retrieved in this turn (made up or recalled from memory)."""
    removed: list[str] = []

    def _drop(match: re.Match) -> str:
        ref = match.group(1)
        if ref in allowed:
            return match.group(0)
        removed.append(ref)
        return ""

    cleaned = _CITATION_SHAPE.sub(_drop, text or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned, removed


def cited_sources(answer: str, sources: list[dict]) -> list[dict]:
    """The retrieved sources that the final answer actually cites, in citation order."""
    by_id = {s["ref_id"]: s for s in sources}
    return [by_id[r] for r in extract_citation_ids(answer, set(by_id)) if r in by_id]


def format_source(s: dict) -> str:
    page = f", p.{s['page']}" if s.get("page") else ""
    return f"[{s['ref_id']}] {s['title']} - {s['source']}{page}"
