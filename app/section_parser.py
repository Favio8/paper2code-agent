"""Section-aware PDF parsing and hyperparameter candidate extraction.

This module sits on top of :mod:`app.pdf_parser`. It uses PyMuPDF
(already a dependency) for text and ``pdfplumber`` (soft dependency)
for table extraction. If ``pdfplumber`` is missing, table extraction
returns ``[]`` and a warning is recorded on the ``PaperDocument``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from .pdf_parser import (
    PDFParseError,
    _HAS_FITZ,
    extract_pages_from_pdf,
    fitz,
)
from .schemas import (
    HyperparameterCandidate,
    PaperDocument,
    PaperSection,
    PaperTable,
)


# Common paper section names we try to detect. Matching is
# case-insensitive, ignores surrounding whitespace, and tolerates a
# leading numbering like "3 ", "3.1 ", or "3.1.2 ".
_KNOWN_SECTION_NAMES: tuple[str, ...] = (
    "Abstract",
    "Introduction",
    "Related Work",
    "Background",
    "Preliminaries",
    "Method",
    "Methods",
    "Methodology",
    "Approach",
    "Model",
    "Model Architecture",
    "Architecture",
    "Experiments",
    "Experimental Setup",
    "Experiments and Results",
    "Implementation Details",
    "Training",
    "Training Details",
    "Results",
    "Discussion",
    "Conclusion",
    "Conclusions",
    "Acknowledgements",
    "Acknowledgments",
    "References",
    "Appendix",
)

# A simple line-shaped heading: optional numbering, then the title.
_HEADING_RE = re.compile(
    r"^\s*(?P<num>(?:\d+(\.\d+)*\.?)?)\s*(?P<title>[A-Z][A-Za-z][A-Za-z &/\-]{0,80})\s*$"
)


# ---------------------------------------------------------------------------
# Pages / text helpers
# ---------------------------------------------------------------------------


def _load_pages(pdf_path: str) -> List[Tuple[int, str]]:
    """Return non-empty pages as ``(page_number_1based, text)``."""
    pages = extract_pages_from_pdf(pdf_path)
    return [(i, t) for i, t in pages if t and t.strip()]


def _require_fitz() -> None:
    if not _HAS_FITZ:
        raise PDFParseError(
            "PyMuPDF (fitz) is not installed. Install it with: pip install PyMuPDF"
        )


# ---------------------------------------------------------------------------
# Title / abstract heuristics
# ---------------------------------------------------------------------------


_TITLE_LINE_MAX = 220
_TITLE_MIN_LEN = 5
_TITLE_MAX_LEN = 180
_TITLE_BLACKLIST_PREFIXES = (
    "arxiv",
    "preprint",
    "submitted",
    "published",
    "under review",
    "abstract",
    "keywords",
    "doi:",
)

# ---------------------------------------------------------------------------
# Boilerplate filters
# ---------------------------------------------------------------------------
#
# PyMuPDF can split an arXiv / Google permission block into many
# individual lines that are individually short and not obviously
# boilerplate.  ``is_boilerplate_line`` therefore matches *single-line*
# tells (long substrings such as "provided proper attribution" or the
# @ / http markers), while ``is_boilerplate_block`` looks at a small
# sliding window of adjacent lines and rejects the whole window when
# it sees a co-occurrence of license / permission / proceedings
# markers.

_BOILERPLATE_KEYWORDS: tuple[str, ...] = (
    "provided proper attribution",
    "reproduce the tables and figures",
    "solely for use in journalistic",
    "scholarly work",
    "all use must include",
    "google hereby grants permission",
    "hereby grants",
    "permission to",
    "all rights reserved",
    "copyright",
    "licence",
    "license",
    "equal contribution",
    "author email",
    "corresponding author",
    "preprint",
    "submitted to",
    "accepted at",
    "published as",
    "under review",
    "https://",
    "http://",
    "www.",
    # Conference / proceedings footer (NeurIPS, ICML, ACL, …).
    "31st conference",
    "30th conference",
    "32nd conference",
    "33rd conference",
    "34th conference",
    "35th conference",
    "advances in neural information processing systems",
    "proceedings of the",
    "presented at the",
    "long beach, ca",
    "vancouver, canada",
    "montreal, canada",
    "new orleans, louisiana",
)


def _has_boilerplate_keyword(low: str) -> bool:
    return any(kw in low for kw in _BOILERPLATE_KEYWORDS)


def is_boilerplate_line(line: str) -> bool:
    """Heuristic: does ``line`` look like license / footer / contact info?"""
    if not line:
        return True
    s = line.strip()
    if not s:
        return True
    low = s.lower()
    if "@" in s:
        return True
    if "http://" in low or "https://" in low or "www." in low:
        return True
    return _has_boilerplate_keyword(low)


# Block-level (multi-line) co-occurrence signals.  Each entry is a
# tuple of substrings; if all of them appear in a small window of
# adjacent first-page lines, the whole window is treated as
# license / permission boilerplate.
#
# Every signal below is a *strong* signal that is unlikely to appear
# in a normal title block: license / permission verbs, reproduction
# verbs, scholarly-use boilerplate, or affiliations / preprint
# stamps.  "Under review as a conference paper at ICLR 2026" is
# *not* one of them — that line on its own is a submission footer
# that legitimately precedes the title, so we leave it to the
# per-line blacklist and never extend a block through it.
_BLOCK_BOILERPLATE_SIGNALS: tuple[tuple[str, ...], ...] = (
    ("google", "permission"),
    ("google", "reproduce", "tables"),
    ("attribution", "reproduce"),
    ("journalistic", "scholarly"),
    ("tables and figures", "attribution"),
    ("author has granted", "permission"),
    ("granted permission", "reproduce"),
    ("hereby grants", "reproduce"),
    ("copyright", "permission"),
    ("license", "permission"),
    ("license", "reproduce"),
    ("rights reserved", "permission"),
    ("rights reserved", "reproduce"),
    ("proceedings", "permission"),
    ("equal contribution", "corresponding"),
    ("arxiv", "preprint"),
)


def is_boilerplate_block(lines: Sequence[str]) -> bool:
    """Heuristic: does a 2-6 line window look like a license / proceedings
    block when the lines are joined together?"""
    if not lines:
        return False
    joined = " ".join((l or "").lower() for l in lines)
    if not joined.strip():
        return False
    for signal in _BLOCK_BOILERPLATE_SIGNALS:
        if all(part in joined for part in signal):
            return True
    return False


# Author / affiliation lines.  Even a *legitimate* first author line
# will usually contain a comma, a digit, or an institution keyword.
_AUTHOR_HINTS: tuple[str, ...] = (
    "university",
    "institute",
    "laboratory",
    "research",
    "department",
    "google",
    "facebook",
    "microsoft",
    "openai",
    "deepmind",
    "@",
    "http://",
    "https://",
    "et al",
)


def _is_strong_author_line(line: str) -> bool:
    """A conservative author-line check used by the merge step.

    Only commits to "this is an author block" when there is a hard
    signal — institution keyword, contact info, or a multi-name list
    separated by commas, *or* a short 2-3 word Title-Case line with
    no stopword.  Title fragments such as "Attention Is" / "All You
    Need" do not match the last rule because they contain a stopword
    like "is" or run to >= 3 words.
    """
    if not line:
        return False
    s = line.strip()
    if not s:
        return False
    low = s.lower()
    if any(h in low for h in _AUTHOR_HINTS):
        return True
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) >= 2 and all(_looks_like_name_token(p) for p in parts):
        return True
    # Single-line 2-3 word Title-Case names without stopwords.
    words = s.split()
    if 1 <= len(words) <= 3 and all(_looks_like_name_token(w) for w in words):
        if not any(w.lower() in _TITLE_CASE_STOPWORDS for w in words):
            return True
    return False


def is_author_line(line: str) -> bool:
    """Heuristic: does ``line`` look like an author / affiliation block?"""
    if not line:
        return False
    s = line.strip()
    if not s:
        return False
    low = s.lower()
    if s.count(",") >= 3:
        return True
    if any(h in low for h in _AUTHOR_HINTS):
        return True
    # Comma-separated list of name-shaped tokens, e.g.
    # "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit"
    # or "Llion Jones, Aidan N. Gomez, Lukasz Kaiser".
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) >= 2 and all(_looks_like_name_token(p) for p in parts):
        return True
    return False


def _strip_trailing_punct(token: str) -> str:
    """Strip common trailing punctuation used by author-line markers
    in arXiv / NeurIPS / ICML PDFs (``"Vaswani*"``, ``"Gomez†"``,
    ``"Kaiser‡"``, etc.).
    """
    if not token:
        return token
    # ``*`` / ``†`` / ``‡`` / ``§`` / ``¶`` / ``‖`` are footnote marks
    # that follow author names.
    out = token
    while out and not out[-1].isalnum():
        out = out[:-1]
    return out


def _looks_like_name_token(tok: str) -> bool:
    """Return True if ``tok`` is plausibly a "Firstname [M.] Lastname"
    sequence — i.e. each whitespace-delimited sub-token starts with an
    uppercase letter, followed by lowercase letters, with an optional
    single capital letter (e.g. middle initial ``N.``)."""
    t = tok.strip()
    if not t:
        return False
    # Strip a trailing footnote marker ("Vaswani*", "Gomez†", …) so
    # that PyMuPDF-rendered author lines still match.
    t = _strip_trailing_punct(t)
    if not t:
        return False
    parts = t.split()
    if not 1 <= len(parts) <= 4:
        return False
    ok = True
    for p in parts:
        # Strip a trailing period from a middle-initial token.
        clean = p[:-1] if p.endswith(".") and len(p) > 1 else p
        if not clean:
            ok = False
            break
        if not clean[:1].isupper():
            ok = False
            break
        rest = clean[1:]
        # Accept a single uppercase initial ("N") or a normal
        # Capitalised word ("Aidan", "Gomez").
        if not (rest == "" or (rest.isalpha() and rest.islower())):
            ok = False
            break
    return ok


# Sentence / abstract openers that should never be a title, even if
# the line is short.
_ABSTRACT_OPENERS: tuple[str, ...] = (
    "we propose",
    "we present",
    "we introduce",
    "we show",
    "we describe",
    "we study",
    "this paper",
    "in this paper",
    "in this work",
    "in this article",
    "the dominant ",
    "the authors",
    "the proposed",
    "provided ",
    "reproduce ",
    "scholarly ",
)


def is_likely_title_line(line: str) -> bool:
    """Heuristic: is ``line`` plausibly a paper title?

    Rejects license / contact / section-heading / abstract-sentence
    text and accepts short, alphabetic, non-terminated candidate
    strings.
    """
    if not line:
        return False
    s = line.strip()
    if not s:
        return False
    if is_boilerplate_line(s):
        return False
    if is_author_line(s):
        return False
    n = len(s)
    if n < _TITLE_MIN_LEN or n > _TITLE_MAX_LEN:
        return False
    low = s.lower()
    if any(low.startswith(p) for p in _TITLE_BLACKLIST_PREFIXES):
        return False
    if s.count(",") >= 3:
        return False
    if s.endswith(".") or s.endswith(",") or s.endswith(":"):
        return False
    if any(low.startswith(o) for o in _ABSTRACT_OPENERS):
        return False
    if not (s[0].isalpha() or s[0].isdigit()):
        return False
    if not any(ch.isalpha() for ch in s):
        return False
    return True


def normalize_line_for_title(line: str) -> str:
    """Strip hyphenated line breaks, collapse whitespace, and trim.

    PyMuPDF sometimes inserts a soft-hyphen at the end of a line or
    splits a title across a hyphen ("Attention" / "Is All You" / "Need").
    Joining with a space is the safe default.
    """
    if not line:
        return ""
    return " ".join(line.split())


def _is_abstract_heading(line: str) -> bool:
    return bool(line and _ABSTRACT_HEAD_RE.match(line))


def _abstract_index(lines: Sequence[str]) -> int:
    """Return the index of the first Abstract heading in ``lines``,
    or ``len(lines)`` if no Abstract is present (treat the whole page
    as title-prefix).
    """
    for i, line in enumerate(lines):
        if _is_abstract_heading(line):
            return i
    return len(lines)


def _score_title_candidate(line: str, *, next_is_author: bool) -> float:
    """Heuristic score for a single title candidate line.

    Higher is better.  Used to pick the best among several surviving
    candidates on the first page.
    """
    s = normalize_line_for_title(line)
    if not s:
        return 0.0
    n = len(s)
    score = 0.0
    if 8 <= n <= 90:
        score += 1.0
    elif n < 8:
        score += 0.3
    else:
        score += 0.5
    words = [w for w in s.split() if any(c.isalpha() for c in w)]
    if 2 <= len(words) <= 12:
        score += 0.5
    if words and _title_case_compliant(words):
        score += 0.7
    elif words and sum(1 for w in words if w[:1].isupper()) >= max(1, len(words) - 1):
        score += 0.3
    if s.count(",") == 0:
        score += 0.4
    elif s.count(",") == 1:
        score += 0.1
    if s[-1] not in ".,:;?!":
        score += 0.2
    if next_is_author:
        score += 0.6
    return score


_TITLE_CASE_STOPWORDS: tuple[str, ...] = (
    "a", "an", "the", "and", "or", "but", "for", "nor", "on", "at", "to",
    "from", "by", "in", "of", "with", "as", "is", "are", "was", "were",
    "all", "you", "your", "our", "their", "this", "that", "these", "those",
    "we", "it", "its", "be", "been", "being",
)


def _title_case_compliant(words: Sequence[str]) -> bool:
    """Return True if every word starts with an uppercase letter, or
    is one of the well-known lower-case stopwords that are usually
    lowercased in English titles (``"for"``, ``"and"``, …)."""
    for w in words:
        clean = w.strip(".,:;()[]{}!?\"'")
        if not clean:
            continue
        if clean[:1].isupper():
            continue
        if clean.lower() in _TITLE_CASE_STOPWORDS:
            continue
        # Tokens with embedded digits (e.g. "TextCNN", "BERT4Rec")
        # are fine if their first letter is uppercase.
        if any(ch.isupper() for ch in clean) and any(ch.isdigit() for ch in clean):
            continue
        return False
    return True


def collect_title_candidates_before_abstract(lines: Sequence[str]) -> list[str]:
    """Return the lines that *could* be the title, before the Abstract.

    Applies boilerplate (line + block), author, and abstract-opener
    filters, then keeps the survivors in their original order.  The
    caller is expected to score and merge them.
    """
    if not lines:
        return []
    abs_idx = _abstract_index(lines)
    head = list(lines[:abs_idx])

    # First, sweep the prefix for license / permission blocks.  We
    # walk a 2-6 line sliding window *forward* — once a window is
    # flagged as a boilerplate block, we mark the window and skip
    # past it.  We never re-test lines that already live inside an
    # already-accepted block, and we never extend a block through a
    # would-be title line, which keeps the heuristic from collapsing
    # "Attention Is All You Need" into the trailing tail of a license
    # window that happened to share a substring.
    survivors: list[str] = [s for s in (l.strip() for l in head) if s]
    drop_idx: set[int] = set()
    n = len(survivors)
    i = 0
    while i < n:
        matched_len = 0
        for w in (2, 3, 4, 5, 6):
            if i + w > n:
                continue
            window = survivors[i : i + w]
            if is_boilerplate_block(window):
                matched_len = w
                break
        if matched_len:
            for j in range(i, i + matched_len):
                drop_idx.add(j)
            i += matched_len
        else:
            i += 1
    survivors = [s for i, s in enumerate(survivors) if i not in drop_idx]

    # Per-line filters.  We deliberately do *not* apply
    # ``is_author_line`` here — author lines legitimately follow the
    # title on the first page, and the merge step is what decides
    # where the title ends.  Applying ``is_author_line`` here would
    # mis-classify short Title-Case strings like "Attention Is" or
    # "All You Need" as an author block.
    cleaned: list[str] = []
    for s in survivors:
        if is_boilerplate_line(s):
            continue
        if _is_abstract_heading(s):
            continue
        low = s.lower()
        if any(low.startswith(o) for o in _ABSTRACT_OPENERS):
            continue
        if any(low.startswith(p) for p in _TITLE_BLACKLIST_PREFIXES):
            continue
        cleaned.append(s)
    return cleaned


def _try_merge_title_fragments(fragments: Sequence[str]) -> Optional[str]:
    """Greedily join adjacent title-like fragments.

    Stops as soon as a strong author signal is encountered (institution
    keyword, contact info, or a 2+ name list).  A 2-word "Firstname
    Lastname" is *not* a strong signal — it could equally well be a
    title fragment like "Attention Is" / "All You Need".

    Caps the join length so a runaway block cannot produce a 300-char
    title.
    """
    if not fragments:
        return None
    out = normalize_line_for_title(fragments[0])
    for nxt in fragments[1:]:
        nxt_norm = normalize_line_for_title(nxt)
        if not nxt_norm:
            break
        if _is_strong_author_line(nxt_norm):
            break
        if is_boilerplate_line(nxt_norm):
            break
        if any(nxt_norm.lower().startswith(o) for o in _ABSTRACT_OPENERS):
            break
        if len(out) + 1 + len(nxt_norm) > 140:
            break
        out = f"{out} {nxt_norm}".strip()
    return out or None


def guess_title_from_first_page(lines: Sequence[str]) -> Optional[str]:
    """Pick the best title from the first-page ``lines``.

    Strategy
    --------
    1. Slice the prefix up to the first ``Abstract`` heading.
    2. Sweep that prefix for a multi-line license / permission block
       (sliding window of 2-6 lines).  Any matching window is dropped.
    3. Run per-line filters (boilerplate / abstract-opener / etc.).
    4. Score each surviving line, with a bonus when the next line
       looks like a strong author signal.
    5. Pick the *first* (leftmost) candidate whose score clears a
       minimum threshold — favouring the title that lives at the top
       of the page rather than the one with the highest absolute
       score, so that "Attention Is" wins over "All You Need" when
       both precede an author block.
    6. Greedily merge up to two adjacent title-like fragments so
       that two-line titles ("Attention Is" / "All You Need") come
       out as a single string.
    7. If no candidate survived, return ``None``.
    """
    if not lines:
        return None
    candidates = collect_title_candidates_before_abstract(lines)
    if not candidates:
        return None

    scored: list[tuple[float, int, str]] = []
    for i, line in enumerate(candidates):
        next_is_author = i + 1 < len(candidates) and _is_strong_author_line(candidates[i + 1])
        scored.append((_score_title_candidate(line, next_is_author=next_is_author), i, line))

    # Pick the first leftmost candidate whose score is positive.
    best_idx = -1
    best_score = 0.0
    for score, idx, _ in scored:
        if score > best_score:
            best_score = score
            best_idx = idx
            # Take the first qualifying candidate.  Continue scanning
            # only to *upgrade* a positive score (rare); otherwise
            # stop at the first hit.
            break
    if best_idx < 0 or best_score <= 0:
        return None
    best_line = candidates[best_idx]

    # Greedy multi-line merge: at most the next 2 adjacent candidates,
    # provided they are still on the title side of any strong author
    # signal (institution keyword / 2+ name list / short 2-3 word
    # Title-Case name).
    merge_window: list[str] = [best_line]
    for j in range(best_idx + 1, min(best_idx + 3, len(candidates))):
        cand = candidates[j]
        if _is_strong_author_line(cand):
            break
        merge_window.append(cand)
    return _try_merge_title_fragments(merge_window)


# Backwards-compatible alias used by older callers / tests.
_guess_title = guess_title_from_first_page


_ABSTRACT_HEAD_RE = re.compile(r"^\s*abstract\s*[:.\-]?\s*$", re.IGNORECASE)


def _guess_abstract(pages: Sequence[Tuple[int, str]]) -> Optional[str]:
    """Take everything between 'Abstract' and the next heading."""
    for page_num, text in pages:
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if _ABSTRACT_HEAD_RE.match(line):
                buf: list[str] = []
                for following in lines[i + 1 :]:
                    s = following.strip()
                    if not s:
                        if buf:
                            # Blank line ends the abstract on first blank.
                            break
                        continue
                    # Stop if we hit a section heading.
                    if _looks_like_heading(s):
                        break
                    buf.append(s)
                if buf:
                    return " ".join(buf).strip()
                # We saw an Abstract heading on this page but no body;
                # don't try other pages.
                return None
    return None


# ---------------------------------------------------------------------------
# Section splitting
# ---------------------------------------------------------------------------


def _looks_like_heading(line: str) -> bool:
    """Heuristic check for 'this single line is a section heading'."""
    s = line.strip()
    if not s or len(s) > 120:
        return False
    low = s.lower()
    if low in {n.lower() for n in _KNOWN_SECTION_NAMES}:
        return True
    # Pattern: "1 Introduction", "2.1 Model Architecture"
    m = _HEADING_RE.match(s)
    if not m:
        return False
    num = m.group("num") or ""
    title = m.group("title").strip()
    if not num:
        # No number — only accept if the title is a known section.
        return title.lower() in {n.lower() for n in _KNOWN_SECTION_NAMES}
    return True


def _normalise_heading(line: str) -> str:
    """Strip leading numbering from a heading line."""
    s = line.strip()
    m = _HEADING_RE.match(s)
    if not m:
        return s
    return m.group("title").strip() or s


def _section_for_name(name: str) -> str:
    """Map a detected heading to one of the canonical section names."""
    low = name.lower()
    for canon in _KNOWN_SECTION_NAMES:
        if low == canon.lower():
            return canon
    return name


def split_sections(
    pages: Sequence[Tuple[int, str]],
) -> List[PaperSection]:
    """Split the paper into sections using heading heuristics.

    Returns an empty list (not an error) if no headings are found.
    """
    sections: list[PaperSection] = []
    current_name: Optional[str] = None
    current_start: Optional[int] = None
    current_lines: list[str] = []
    current_pages: set[int] = set()

    def _flush(end_page: Optional[int]) -> None:
        nonlocal current_name, current_start, current_lines, current_pages
        if current_name is not None:
            text = "\n".join(current_lines).strip()
            sp = min(current_pages) if current_pages else current_start
            ep = end_page if end_page is not None else (max(current_pages) if current_pages else current_start)
            sections.append(
                PaperSection(
                    name=current_name,
                    text=text,
                    start_page=sp,
                    end_page=ep,
                )
            )
        current_name = None
        current_start = None
        current_lines = []
        current_pages = set()

    for page_num, text in pages:
        page_lines = text.splitlines()
        for line in page_lines:
            if _looks_like_heading(line):
                # Heading found: close out the previous section first.
                _flush(page_num)
                current_name = _section_for_name(_normalise_heading(line))
                current_start = page_num
                current_pages = {page_num}
                current_lines = []
            else:
                if current_name is not None:
                    current_lines.append(line)
                    current_pages.add(page_num)
    _flush(end_page=None)
    return sections


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _try_import_pdfplumber():
    try:
        import pdfplumber  # type: ignore
    except Exception:
        return None
    return pdfplumber


def _table_to_markdown(rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return ""
    cleaned: list[list[str]] = []
    for row in rows:
        cleaned.append([("" if c is None else str(c)).strip() for c in row])
    header = cleaned[0]
    body = cleaned[1:] if len(cleaned) > 1 else []
    md_lines: list[str] = []
    md_lines.append("| " + " | ".join(header) + " |")
    md_lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in body:
        if len(row) < len(header):
            row = list(row) + [""] * (len(header) - len(row))
        elif len(row) > len(header):
            row = row[: len(header)]
        md_lines.append("| " + " | ".join(row) + " |")
    return "\n".join(md_lines)


def extract_tables_from_pdf(pdf_path: str) -> List[PaperTable]:
    """Extract tables page-by-page using pdfplumber. Returns ``[]`` if unavailable."""
    plumb = _try_import_pdfplumber()
    if plumb is None:
        return []
    out: list[PaperTable] = []
    try:
        with plumb.open(str(pdf_path)) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                try:
                    tables = page.extract_tables() or []
                except Exception:
                    tables = []
                for t in tables:
                    if not t:
                        continue
                    rows = [[c if c is not None else "" for c in row] for row in t]
                    # Drop fully-empty tables.
                    if all(not any(cells) for cells in rows):
                        continue
                    out.append(
                        PaperTable(
                            page=idx,
                            caption=None,
                            markdown=_table_to_markdown(rows),
                            raw=rows,
                        )
                    )
    except Exception:
        return out
    return out


# ---------------------------------------------------------------------------
# Hyperparameter candidate extraction
# ---------------------------------------------------------------------------


_HP_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("optimizer", re.compile(r"(?:optimizer|optim(?:izer)?|optimization\s+algorithm)\s*[=:]\s*([A-Za-z][A-Za-z\-]{2,15})", re.IGNORECASE)),
    ("optimizer", re.compile(r"\b(AdamW?|SGD|RMSprop|Adagrad|Adamax|AdaDelta|Lion|LAMB|Nadam|Ftrl)\b(?=\s+(?:optimizer|optimiser))", re.IGNORECASE)),
    ("learning_rate", re.compile(r"(?:learning\s*rate|lr)\s*[=:of OF]{0,3}\s*([0-9]+(?:\.[0-9]+)?(?:e[\-\+]?\d+)?)\b", re.IGNORECASE)),
    ("learning_rate", re.compile(r"\blr\s*=\s*([0-9]+(?:\.[0-9]+)?(?:e[\-\+]?\d+)?)\b", re.IGNORECASE)),
    ("batch_size", re.compile(r"(?:batch\s*size|mini[\-\s]?batch\s*size|bs)\s*[=:of]{0,3}\s*([0-9]{1,6})\b", re.IGNORECASE)),
    ("epochs", re.compile(r"(?:for|over)\s+([0-9]{1,5})\s+(?:epochs?)", re.IGNORECASE)),
    ("dropout", re.compile(r"drop[\-\s]?out\s*(?:rate|probability)?\s*[=:]?\s*(0?\.[0-9]+|[01](?:\.[0-9]+)?)", re.IGNORECASE)),
    ("weight_decay", re.compile(r"weight\s*decay\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?(?:e[\-\+]?\d+)?)", re.IGNORECASE)),
    ("warmup", re.compile(r"warm[\-\s]?up\s*(?:steps)?\s*[=:]?\s*([0-9]{1,6})", re.IGNORECASE)),
    ("max_length", re.compile(r"max(?:imum)?\s*(?:seq(?:uence)?\s*)?length\s*[=:]?\s*([0-9]{1,5})", re.IGNORECASE)),
    ("sequence_length", re.compile(r"sequence\s*length\s*[=:]?\s*([0-9]{1,5})", re.IGNORECASE)),
    ("hidden_size", re.compile(r"(?:hidden\s*(?:size|dim)|d_model|model\s*dim)\s*[=:]?\s*([0-9]{1,5})", re.IGNORECASE)),
    ("embedding_size", re.compile(r"(?:embedding\s*(?:size|dim)|embed(?:ding)?\s*dim)\s*[=:]?\s*([0-9]{1,5})", re.IGNORECASE)),
    ("kernel_size", re.compile(r"kernel\s*size(?:s)?\s*[=:]?\s*([0-9]{1,3}(?:\s*,\s*[0-9]{1,3})*)", re.IGNORECASE)),
    ("num_layers", re.compile(r"(?:num(?:ber)?\s*(?:of\s*)?layers|n_layers|depth)\s*[=:]?\s*([0-9]{1,3})", re.IGNORECASE)),
)


_EXPERIMENT_SECTION_KEYWORDS = (
    "experiments",
    "experimental setup",
    "implementation details",
    "training",
    "training details",
    "model",
    "architecture",
)


def _is_experiment_section(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in _EXPERIMENT_SECTION_KEYWORDS)


def _snippet(text: str, start: int, end: int, max_len: int = 300) -> str:
    s = max(0, start - 60)
    e = min(len(text), end + 60)
    snippet = text[s:e]
    if len(snippet) > max_len:
        snippet = snippet[: max_len // 2] + " … " + snippet[-max_len // 2 :]
    return snippet.replace("\n", " ").strip()


def extract_hyperparameter_candidates(
    text: str,
    sections: Optional[Sequence[PaperSection]] = None,
) -> List[HyperparameterCandidate]:
    """Return hyperparameter candidates found in ``text`` and (optionally) ``sections``."""
    candidates: list[HyperparameterCandidate] = []
    seen: set[tuple[str, str]] = set()

    def _scan(scan_text: str, confidence: float, page: Optional[int], source: str) -> None:
        for hp_name, pattern in _HP_RULES:
            for m in pattern.finditer(scan_text):
                value = m.group(1).strip()
                key = (hp_name, value.lower())
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(
                    HyperparameterCandidate(
                        name=hp_name,
                        value=value,
                        source=_snippet(scan_text, m.start(), m.end()),
                        page=page,
                        confidence=confidence,
                    )
                )

    if sections:
        for sec in sections:
            if not sec.text:
                continue
            conf = 0.8 if _is_experiment_section(sec.name) else 0.5
            _scan(sec.text, conf, sec.start_page, source=sec.name)
    # Always scan full text too, with lower confidence, to fill in
    # gaps if sections were empty or headings were missed.
    _scan(text or "", 0.4, page=None, source="full_text")

    # Deduplicate by (name, value) keeping the highest confidence.
    by_key: dict[tuple[str, str], HyperparameterCandidate] = {}
    for c in candidates:
        key = (c.name, c.value.lower())
        prev = by_key.get(key)
        if prev is None or c.confidence > prev.confidence:
            by_key[key] = c
    return list(by_key.values())


# ---------------------------------------------------------------------------
# Top-level document extraction
# ---------------------------------------------------------------------------


def extract_paper_document_from_pdf(pdf_path: str) -> PaperDocument:
    """Build a :class:`PaperDocument` from ``pdf_path``.

    The function never raises for a parsed-but-content-poor PDF; it
    records a warning and returns the partial document. A truly broken
    file (missing, not a PDF, encrypted) still raises the usual
    :class:`PDFParseError` / :class:`FileNotFoundError`.
    """
    _require_fitz()
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise PDFParseError(f"File does not have a .pdf extension: {pdf_path}")
    if not path.is_file():
        raise PDFParseError(f"PDF path is not a file: {pdf_path}")

    warnings: list[str] = []
    pages = _load_pages(pdf_path)
    if not pages:
        raise PDFParseError(
            f"No extractable text in PDF: {pdf_path}. "
            "It may be a scanned image or a broken file."
        )

    raw_text = "\n\n".join(t for _, t in pages).strip()
    first_page_lines = pages[0][1].splitlines() if pages else []
    title = guess_title_from_first_page(first_page_lines)
    abstract = _guess_abstract(pages)
    sections = split_sections(pages)
    if not sections:
        warnings.append("section parser: no section headings detected; returning raw_text only")

    # Tables
    tables: list[PaperTable] = []
    if _try_import_pdfplumber() is None:
        warnings.append("pdfplumber is not installed; skipping table extraction")
    else:
        try:
            tables = extract_tables_from_pdf(pdf_path)
        except Exception as exc:  # pragma: no cover - depends on file
            warnings.append(f"table extraction failed: {exc}")

    # Hyperparameters
    candidates = extract_hyperparameter_candidates(raw_text, sections=sections)

    if title is None:
        warnings.append("title heuristic could not find a title line")
    if abstract is None:
        warnings.append("abstract heuristic could not locate an Abstract section")

    return PaperDocument(
        title=title,
        abstract=abstract,
        raw_text=raw_text,
        sections=sections,
        tables=tables,
        candidate_hyperparameters=candidates,
        warnings=warnings,
    )
