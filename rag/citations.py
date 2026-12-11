"""Citation formatting and source validation for retrieved knowledge documents."""
import re
from collections.abc import Sequence
from pathlib import PureWindowsPath

import numpy as np
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_core.messages import ToolMessage

_CITATION_SHAPE = re.compile(r"\[((?:KB|[A-Z]{2,10})-(?:[A-Z]{2,5}-)?\d{2,3})\]")
_FILE_CITATION = re.compile(
    r"\[((?:[A-Za-z0-9 _().-]+\.[A-Za-z0-9]{1,8})(?:\s*,\s*[A-Za-z0-9 _().-]+\.[A-Za-z0-9]{1,8})*)\]"
)


def source_filename(source: str) -> str:
    """Return a readable basename for either POSIX or Windows source paths."""
    normalized = (source or "unknown").replace("\\", "/")
    return PureWindowsPath(normalized).name


def turn_messages(messages: list) -> list:
    """Return messages produced after the latest user message."""
    for i in range(len(messages) - 1, -1, -1):
        if getattr(messages[i], "type", "") == "human":
            return list(messages[i + 1:])
    return list(messages)


def collect_turn_sources(turn: list) -> list[dict]:
    """Collect retrieved chunks, keeping the highest-scoring copy of each article."""
    best: dict[str, dict] = {}
    for message in turn:
        if isinstance(message, ToolMessage) and getattr(message, "name", None) == "knowledge_search":
            for source in (getattr(message, "artifact", None) or []):
                if isinstance(source, dict) and source.get("ref_id"):
                    old = best.get(source["ref_id"])
                    if old is None or source.get("score", 0) > old.get("score", 0):
                        best[source["ref_id"]] = source
    return sorted(best.values(), key=lambda source: source.get("score", 0), reverse=True)


def _citation_filenames(text: str) -> list[tuple[int, str]]:
    """Find source filenames inside square-bracket citations."""
    found = []
    for match in _FILE_CITATION.finditer(text or ""):
        for filename in match.group(1).split(","):
            found.append((match.start(), filename.strip()))
    return found


def extract_citation_ids(text: str, allowed: set[str] | None = None) -> list[str]:
    """Return citation identifiers or allowed source filenames in order of appearance."""
    found: list[tuple[int, str]] = [(m.start(), m.group(1)) for m in _CITATION_SHAPE.finditer(text or "")]
    if allowed:
        found.extend((pos, filename) for pos, filename in _citation_filenames(text)
                     if filename in allowed)
        for ref in allowed:
            for match in re.finditer(re.escape(f"[{ref}]"), text or ""):
                found.append((match.start(), ref))
    return list(dict.fromkeys(item[1] for item in sorted(found)))


def sanitize_citations(text: str, allowed: set[str]) -> tuple[str, list[str]]:
    """Remove unapproved article IDs and filenames, returning what was removed."""
    removed: list[str] = []

    def drop_article_id(match: re.Match) -> str:
        """Remove an article ID unless it is in the allowed set."""
        ref = match.group(1)
        if ref in allowed:
            return match.group(0)
        removed.append(ref)
        return ""

    cleaned = _CITATION_SHAPE.sub(drop_article_id, text or "")

    def filter_files(match: re.Match) -> str:
        """Keep only retrieved filenames in a citation group."""
        filenames = [part.strip() for part in match.group(1).split(",")]
        approved = [filename for filename in filenames if filename in allowed]
        removed.extend(filename for filename in filenames if filename not in allowed)
        return f"[{', '.join(approved)}]" if approved else ""

    cleaned = _FILE_CITATION.sub(filter_files, cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned.strip(), removed


def _source_text(source: dict | Document) -> str:
    """Read content from a retrieval dictionary or LangChain document."""
    if isinstance(source, Document):
        return source.page_content
    return str(source.get("text") or source.get("page_content") or "")


def _source_name(source: dict | Document) -> str:
    """Read the source filename from a retrieval dictionary or LangChain document."""
    if isinstance(source, Document):
        name = source.metadata.get("source", "unknown")
    else:
        name = source.get("source", "unknown")
    return source_filename(str(name))


def strip_inline_citations(text: str) -> str:
    """Remove article-ID and source-file citations from answer text.

    Citations are presented in the Sources panel instead of repeated inline.
    """
    cleaned = _CITATION_SHAPE.sub("", text or "")
    cleaned = re.sub(r"\[[A-Z][A-Za-z0-9_-]*(?:-[A-Za-z0-9_-]+)+\]", "", cleaned)
    cleaned = re.sub(r"\[[^\[\]\r\n]*\.[A-Za-z0-9]{1,8}(?:\s*,\s*[^\[\]\r\n]*\.[A-Za-z0-9]{1,8})*\]", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def generate_citations(summary: str, docs: Sequence[dict | Document], top_k: int = 2) -> str:
    """Return answer text without inline citations.

    Retrieved source details are displayed separately in the Sources panel.
    The `docs` and `top_k` arguments are retained for compatibility.
    """
    return strip_inline_citations(summary)


def cited_sources(answer: str, sources: list[dict], max_sources: int = 2) -> list[dict]:
    """Return only answer-relevant retrieved sources, with at most two entries."""
    if not sources:
        return []

    by_ref = {source["ref_id"]: source for source in sources}
    by_filename = {}
    for source in sources:
        by_filename.setdefault(source_filename(source.get("source", "")), source)

    allowed = set(by_ref) | set(by_filename)
    cited = extract_citation_ids(answer, allowed)
    result, seen = [], set()
    for citation in cited:
        source = by_ref.get(citation) or by_filename.get(citation)
        if source and source["ref_id"] not in seen:
            seen.add(source["ref_id"])
            result.append(source)
            if len(result) >= max_sources:
                return result
    if result:
        return result

    # If the answer has no inline citation, rank sources against the answer text.
    # This prevents an unrelated higher-ranked article from appearing beside a relevant one.
    answer_text = (answer or "").strip()
    if not answer_text:
        return []

    candidates = []
    for source in sources:
        ref_id = source.get("ref_id")
        if ref_id in seen:
            continue
        source_text = " ".join(filter(None, (
            str(source.get("title") or ""),
            str(source.get("text") or source.get("page_content") or ""),
        ))).strip()
        if source_text:
            candidates.append((source, source_text))

    if not candidates:
        return []

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([answer_text] + [text for _, text in candidates])
        similarities = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except ValueError:
        return []

    ranked = sorted(
        zip(candidates, similarities),
        key=lambda item: item[1],
        reverse=True,
    )

    # Preserve a clearly retrieved source for concise answers that share meaningful
    # article keywords even when TF-IDF similarity is too low by itself.
    answer_words = {
        word for word in re.findall(r"[a-z0-9]+", answer_text.lower())
        if len(word) >= 4
    }
    for (source, source_text), similarity in ranked:
        source_words = {
            word for word in re.findall(r"[a-z0-9]+", source_text.lower())
            if len(word) >= 4
        }
        if answer_words & source_words and similarity >= 0.02:
            ref_id = source["ref_id"]
            seen.add(ref_id)
            result.append(source)
            if len(result) >= max_sources:
                break

    if result:
        return result

    relevance_threshold = 0.05
    for (source, _source_text), similarity in ranked:
        if similarity < relevance_threshold:
            continue
        ref_id = source["ref_id"]
        if ref_id not in seen:
            seen.add(ref_id)
            result.append(source)
            if len(result) >= max_sources:
                break
    if not result and ranked:
        top_source = ranked[0][0][0]
        if top_source.get("ref_id") not in seen:
            result.append(top_source)
    return result


def format_source(source: dict) -> str:
    """Format one source for display in the chat's Sources panel."""
    page = f", p.{source['page']}" if source.get("page") else ""
    return f"[{source['ref_id']}] {source['title']} - {source['source']}{page}"
