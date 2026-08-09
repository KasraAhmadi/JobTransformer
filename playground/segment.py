"""Sentence / paragraph segmentation for span-level attribution.

Token-level highlights are hard to read: entmax puts mass on 18-34 individual
word-pieces scattered through the document, and a reader has to reassemble the
sentence around each one.  Attention mass is instead accumulated over spans, so
the UI can highlight whole paragraphs.

The policy:

  1. Split unconditionally on the BASE delimiter.  Which one that is depends on
     ``order``:

     * ``"paragraph_first"`` -- hard line breaks.  A resume bullet or a JD
       section header is a unit of meaning on its own, and splitting it into
       clauses buries that.
     * ``"sentence_first"`` -- a period followed by whitespace.

  2. Count words in each piece.  A piece with at least ``min_words`` words is
     long enough to split further, using the remaining delimiters in order:
     the other base delimiter, then bullet/list markers, then a balanced
     hard-wrap on a word boundary.  A piece under ``min_words`` is passed
     through untouched.  Splitting stops as soon as a piece is under the
     threshold, so ``min_words`` is a genuine ceiling on span length.

  3. Fragments under ``merge_below_words`` are merged into a neighbour, but only
     when the result still fits under ``min_words`` -- a merge must not undo
     step 2.  Without this a stray "5." or a lone bullet glyph becomes a
     one-token span, which trivially wins the attention-per-token ranking on a
     single token's weight.

A period only ends a sentence when whitespace follows it, so "github.com/foo",
"3.5 years" and "v1.2" stay intact.  Whitespace alone is not sufficient either:
a period closing an abbreviation ("B.S. Computer Science", "Ph.D.", "etc.",
"Inc.") is not a terminator, and a resume has plenty of those.

Resume and JD get different thresholds: resume bullets are short and dense, JD
prose runs long, and a threshold tuned for one over-fragments the other.  The
shipped defaults come from the sweep in ``tuning/`` -- see ``tuning/REPORT.md``.

Segments tile the source exactly -- ``"".join(text[s:e] for s, e in spans)``
reproduces ``text``, whitespace included -- so the UI can render the document by
concatenating spans without losing formatting.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"\S+")

# A period ends a sentence only when whitespace follows it, or when it is the
# last character. `?` and `!` are equally unambiguous terminators, and unlike
# `.` they never appear mid-token, so they need no lookahead.
_SENTENCE = re.compile(r"\.(?=\s)|[?!](?=\s)|[.?!]\Z")
_LINEBREAK = re.compile(r"[\r\n]+")
# Bullets, list separators and tab/multi-space columns -- the usual structure in
# a resume that carries no sentence punctuation at all.
_MARKER = re.compile(r"[;•·▪◦|]+|\t+| {2,}|(?:^|\s)[-*]\s")

# Periods that close an abbreviation rather than a sentence. The single-letter
# case covers initials and degree suffixes -- "B.S.", "Ph.D." and "U.S." all end
# on a one-letter token, so one rule handles the whole family.
_ABBREVIATION = re.compile(
    r"(?:^|[\s(\[/.])(?:[A-Za-z]|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|al|approx|"
    r"Inc|Ltd|LLC|Corp|Co|Dept|Univ|Fig|No|Vol|Est|Jan|Feb|Mar|Apr|Jun|Jul|"
    r"Aug|Sep|Sept|Oct|Nov|Dec)\.$",
    re.IGNORECASE,
)
_LOOKBACK = 12

ORDERS = {
    # order name -> (base delimiter, fallback delimiters in order of use)
    "paragraph_first": (_LINEBREAK, (_SENTENCE, _MARKER)),
    "sentence_first": (_SENTENCE, (_LINEBREAK, _MARKER)),
}

# Measured, not guessed -- see tuning/REPORT.md. Equal-budget span-deletion
# faithfulness turned out FLAT across thresholds and orders on 80 real test pairs
# (every cell inside every other cell's bootstrap CI), so the tie is broken on
# readability, and both sides are set to the threshold that caps the 90th
# percentile span at ~29 words. JD gets the higher number because real JDs are
# already bulleted (27 natural units per doc, median 8 words) and a high
# threshold preserves those lines whole; real resumes are frequently flattened
# to a single line with no sentence punctuation, so a lower threshold is needed
# to keep spans scannable.
DEFAULT_ORDER = "paragraph_first"
DEFAULT_RESUME_MIN_WORDS = 30
DEFAULT_JD_MIN_WORDS = 40
# 5, not 3: at 3, HALF of all top-ranked resume spans were under six words --
# headings like "About the role" winning the per-token ranking on four tokens of
# evidence. Raising it to 5 cut that to 13% (resume) and 15% (JD) while leaving
# faithfulness flat-to-better, so it costs nothing. Above 5 faithfulness falls.
DEFAULT_MERGE_BELOW_WORDS = 5


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


def _cuts(pattern: re.Pattern[str], text: str) -> list[int]:
    """Offsets to cut at, after each delimiter match."""
    out = []
    for match in pattern.finditer(text):
        end = match.end()
        if not 0 < end < len(text):
            continue
        if pattern is _SENTENCE and _ABBREVIATION.search(text[max(0, end - _LOOKBACK):end]):
            continue
        out.append(end)
    return out


def _hard_wrap(text: str, start: int, min_words: int) -> list[tuple[int, int]]:
    """Last resort: cut on word boundaries so min_words is never exceeded.

    Chunks are balanced rather than greedy. Greedy wrapping of 27 words at 25
    leaves a 2-word orphan, which then reads as its own "sentence" and, being
    tiny, tops the attention-per-token ranking on almost no evidence.
    """
    words = list(_WORD.finditer(text))
    # min_words is the length at which a piece BECOMES splittable, so a span may
    # hold at most min_words - 1.
    cap = max(1, min_words - 1)
    if len(words) <= cap:
        return [(start, start + len(text))]
    chunks = -(-len(words) // cap)
    per = -(-len(words) // chunks)
    spans, prev = [], 0
    for i in range(per, len(words), per):
        cut = words[i].start()
        spans.append((start + prev, start + cut))
        prev = cut
    spans.append((start + prev, start + len(text)))
    return spans


def _split_long(
    text: str,
    start: int,
    min_words: int,
    fallbacks: tuple[re.Pattern[str], ...],
    level: int,
) -> list[tuple[int, int]]:
    """Break an over-long chunk using progressively weaker delimiters."""
    if count_words(text) < min_words:
        return [(start, start + len(text))]
    for depth in range(level, len(fallbacks)):
        cuts = _cuts(fallbacks[depth], text)
        if not cuts:
            continue
        spans, prev = [], 0
        for cut in cuts + [len(text)]:
            if cut <= prev:
                continue
            spans.extend(_split_long(text[prev:cut], start + prev, min_words,
                                     fallbacks, depth + 1))
            prev = cut
        return spans
    return _hard_wrap(text, start, min_words)


def _merge_short(
    text: str, spans: list[tuple[int, int]], merge_below: int, min_words: int
) -> list[tuple[int, int]]:
    """Fold sub-threshold fragments (and whitespace-only spans) into a neighbour.

    A merge is skipped when the combined span would reach ``min_words``; step 2
    of the policy wins over step 3.
    """
    def fits(a, b):
        return count_words(text[a[0]:b[1]]) < min_words

    merged: list[tuple[int, int]] = []
    for span in spans:
        short = count_words(text[span[0]:span[1]]) < merge_below
        if merged and short and fits(merged[-1], span):
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)
    # The first span has no predecessor to merge backwards into, so fold forwards.
    while (len(merged) > 1
           and count_words(text[merged[0][0]:merged[0][1]]) < merge_below
           and fits(merged[0], merged[1])):
        merged[0] = (merged[0][0], merged[1][1])
        del merged[1]
    return merged


def segment_spans(
    text: str,
    min_words: int = DEFAULT_JD_MIN_WORDS,
    merge_below_words: int = DEFAULT_MERGE_BELOW_WORDS,
    order: str = DEFAULT_ORDER,
) -> list[tuple[int, int]]:
    """Return (start, end) character spans that tile ``text`` exactly.

    ``min_words`` is the length at which a paragraph is long enough to be split
    further; spans come back strictly shorter than it (bar the merge in step 3).
    """
    if not text:
        return []
    min_words = max(2, int(min_words))
    merge_below_words = max(0, min(min_words - 1, int(merge_below_words)))
    base, fallbacks = ORDERS[order]

    pieces, prev = [], 0
    for cut in _cuts(base, text):
        pieces.append((prev, cut))
        prev = cut
    if prev < len(text):
        pieces.append((prev, len(text)))

    spans: list[tuple[int, int]] = []
    for start, end in pieces:
        spans.extend(_split_long(text[start:end], start, min_words, fallbacks, 0))
    return _merge_short(text, spans, merge_below_words, min_words)
