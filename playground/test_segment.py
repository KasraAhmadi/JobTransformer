#!/usr/bin/env python3
"""Checks for the segmentation policy. Run: python3 test_segment.py"""
import sys

from segment import ORDERS, count_words, segment_spans

FAIL = 0


def check(name, cond, detail=""):
    global FAIL
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}{'' if cond else '  <- ' + detail}")
    FAIL += not cond


def spans_text(text, **kw):
    return [text[s:e] for s, e in segment_spans(text, **kw)]


print("1. tiling is lossless (both orders)")
for order in ORDERS:
    for sample in [
        "",
        "One sentence.",
        "First. Second. Third.",
        "Bullets\n- alpha\n- beta\n",
        "   leading and trailing whitespace   ",
        "No terminator at all",
    ]:
        got = "".join(spans_text(sample, min_words=6, merge_below_words=0, order=order))
        check(f"{order[:9]} {sample[:26]!r}", got == sample, f"{got!r}")

print("\n2. '.' is a delimiter only with whitespace after it")
kw = dict(min_words=99, merge_below_words=0, order="sentence_first")
t = "See github.com/foo for v1.2 details. Then apply."
check("url/version survive", spans_text(t, **kw) == ["See github.com/foo for v1.2 details.", " Then apply."])
t2 = "Built 3.5 years of ETL. Shipped it."
check("decimal survives", spans_text(t2, **kw) == ["Built 3.5 years of ETL.", " Shipped it."])
check("trailing period ends a span", spans_text("Alone.", **kw) == ["Alone."])

print("\n2b. abbreviations are not sentence ends")
for text, want in [
    ("Education B.S. Computer Science, 2025. Next line.",
     ["Education B.S. Computer Science, 2025.", " Next line."]),
    ("Holds a Ph.D. in statistics. Teaches too.", ["Holds a Ph.D. in statistics.", " Teaches too."]),
    ("Worked at Acme Inc. on search. Then left.", ["Worked at Acme Inc. on search.", " Then left."]),
    ("Python, SQL, etc. were used daily.", ["Python, SQL, etc. were used daily."]),
    ("Reported to A. Morgan directly.", ["Reported to A. Morgan directly."]),
    ("Shipped it. Owned it.", ["Shipped it.", " Owned it."]),
]:
    check(repr(text[:38]), spans_text(text, **kw) == want, f"{spans_text(text, **kw)}")

print("\n3. min_words is a hard ceiling on span length")
long_line = " ".join(f"w{i}" for i in range(200))
for order in ORDERS:
    for mw in (6, 12, 25, 45):
        for mb in (0, 3):
            for kind, text in (
                ("no punctuation", long_line),
                ("newlines", long_line.replace(" ", "\n", 40)),
                ("bullets", "• " + long_line.replace(" ", " • ", 30)),
                ("sentences", long_line.replace(" ", ". ", 20)),
            ):
                over = [w for s, e in segment_spans(text, min_words=mw, merge_below_words=mb,
                                                    order=order)
                        if (w := count_words(text[s:e])) >= mw]
                check(f"{order[:9]} min_words={mw:<3} merge={mb} {kind}", not over,
                      f"spans with {over} words")

print("\n4. short pieces are left alone")
t = "Led the team. Owned the roadmap. Shipped v2."
check("sentence_first keeps three", spans_text(t, min_words=25, merge_below_words=0,
                                               order="sentence_first")
      == ["Led the team.", " Owned the roadmap.", " Shipped v2."])
check("paragraph_first keeps one line whole",
      spans_text(t, min_words=25, merge_below_words=0, order="paragraph_first") == [t])

print("\n5. split order changes the base unit")
t = "Alpha beta gamma. Delta epsilon.\nSecond line here. And more."
# A paragraph owns its trailing newline, exactly as a sentence owns its period.
check("paragraph_first cuts on the newline first",
      spans_text(t, min_words=99, merge_below_words=0, order="paragraph_first")
      == ["Alpha beta gamma. Delta epsilon.\n", "Second line here. And more."])
check("sentence_first cuts on periods first",
      len(spans_text(t, min_words=99, merge_below_words=0, order="sentence_first")) == 4)
check("paragraph_first falls back to sentences when long",
      len(spans_text(t, min_words=4, merge_below_words=0, order="paragraph_first")) > 2)

print("\n6. merge_below_words folds fragments")
t = "Yes. I led a platform team of nine engineers across two continents."
kws = dict(min_words=25, order="sentence_first")
check("'Yes.' is absorbed", len(segment_spans(t, merge_below_words=3, **kws)) == 1)
check("...but kept at 0", len(segment_spans(t, merge_below_words=0, **kws)) == 2)
t = "I led a platform team of nine engineers across two continents. Yes."
check("trailing fragment absorbed", len(segment_spans(t, merge_below_words=3, **kws)) == 1)
check("whitespace-only never stands alone",
      all(count_words(t[s:e]) > 0 for s, e in segment_spans("a b.\n\n\nc d.", merge_below_words=2)))

print("\n7. spans are ordered, non-empty and contiguous")
t = "Alpha beta.\n\n• gamma delta\n• epsilon zeta. Eta theta iota kappa lambda mu."
sp = segment_spans(t, min_words=7, merge_below_words=2, order="paragraph_first")
check("ordered + contiguous", all(sp[i][1] == sp[i + 1][0] for i in range(len(sp) - 1)))
check("non-empty", all(e > s for s, e in sp))
check("covers the string", sp[0][0] == 0 and sp[-1][1] == len(t))
for s, e in sp:
    print(f"        {count_words(t[s:e]):>2}w  {t[s:e]!r}")

print(f"\n{'ALL PASS' if not FAIL else str(FAIL) + ' FAILURES'}")
sys.exit(1 if FAIL else 0)
