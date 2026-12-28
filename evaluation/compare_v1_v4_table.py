"""Deterministic comparison of what V1 and v4 hand to the model for the Visiting question.

This measures the CONTEXT each engine would provide, not the model's answer. It uses the
extracted text of SSPU PDF page 115 stored in tests/fixtures/. It does not run embeddings
or the language model. Retrieval is therefore reported only as a lexical proxy.

Usage: PYTHONPATH=. python evaluation/compare_v1_v4_table.py
"""
import re
from pathlib import Path

from athena.engine import _chunks                      # V1 chunking, unchanged
from athena.tables import extract_facts, find_context, prose_without_tables

FX = Path("tests/fixtures")
plain = (FX / "sspu_p115_plain.txt").read_text(encoding="utf-8")
layout = (FX / "sspu_p115_layout.txt").read_text(encoding="utf-8")

QUESTION = ("How many Assistant Professors are listed under Faculty (Visiting), "
            "and what are the male, female and total counts?")
CORRECT = "Male 3, Female 3, Total 6"
WRONG_MARKERS = ["Female 8", "Total 11"]


def v1_passages():
    return [("V1 prose chunk", c) for c in _chunks(plain)]


def v4_passages():
    ctx = find_context(layout)
    facts_obj = extract_facts(layout, ctx)
    prose = [("v4 prose chunk", c) for c in _chunks(prose_without_tables(layout, facts_obj))]
    facts = [("v4 table fact", f.text) for f in facts_obj]
    return prose + facts


def lexical_top1(passages):
    words = {w for w in re.findall(r"[a-z]+", QUESTION.lower()) if len(w) > 3}
    def score(p):
        return sum(1 for w in words if w in p[1].lower())
    return max(passages, key=score)


def visiting_passages(passages):
    return [p for p in passages if "Visiting" in p[1]]


def mixes_blocks(text):
    """True if one passage carries numbers from BOTH the regular and visiting Assistant Professor rows.

    Regular row (printed): 04 03 8. Visiting row: 03 03 6. Fact format: 'Male 4' / 'Male 3'.
    """
    flat = re.sub(r"\s+", " ", text)
    regular = bool(re.search(r"Assistant Professor 04 03 8|Assistant Professor: Male 4, Female 3, Total 8", flat))
    visiting = bool(re.search(r"Assistant Professor 03 03 6|Assistant Professor: Male 3, Female 3, Total 6", flat))
    return regular and visiting


def has_correct_row(text):
    flat = re.sub(r"\s+", " ", text)
    return bool(re.search(r"Assistant Professor 03 03 6|Male 3, Female 3, Total 6", flat))


def report(name, passages):
    vis = visiting_passages(passages)
    mixed = [p for p in passages if mixes_blocks(p[1])]
    top = lexical_top1(passages)
    print(f"--- {name}")
    print(f"  passages total:                       {len(passages)}")
    print(f"  passages mentioning 'Visiting':        {len(vis)}")
    print(f"  passages carrying BOTH regular and visiting Assistant Professor figures: {len(mixed)}")
    print(f"  wrong figures (Female 8 / Total 11) in visiting passages: "
          f"{sum(any(w in p[1] for w in WRONG_MARKERS) for p in vis)}")
    print(f"  lexical top-1 is {top[0]!r}; contains the correct visiting row: {has_correct_row(top[1])}")
    print(f"  lexical top-1 text: {top[1][:160]!r}")


if __name__ == "__main__":
    report("V1 (flattened text, 850-char chunks)", v1_passages())
    report("v4 (prose chunks + table facts)", v4_passages())
    print("\nNOTE: lexical top-1 is a word-overlap proxy, not the MiniLM retrieval used by the app.")
    print("The language model's final answer was NOT run here.")
