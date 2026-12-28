"""Table-aware fact extraction for layout-mode PDF text.

Plain text extraction flattens tables: a value such as "03" loses the header it
belongs to. This module reads text extracted with pypdf layout mode, aligns each
numeric value to its column header by character position, and emits one short,
self-describing fact per table row. The engine indexes these facts alongside the
ordinary prose passages (V1 behaviour is unchanged unless the v3 engine is selected).

Supported layouts (both verified against SSPU Annual Report 2023-24, PDF p.115):
  * "Faculty (Regular|Visiting)" blocks with Male / Female / Total columns.
  * Year-grouped intake tables with an M / F / T sub-header under each year.
"""
import re
from dataclasses import dataclass

NUMERIC = re.compile(r"(?<!\S)(\d+|NA)(?!\S)")
YEAR = re.compile(r"(?<!\S)(20\d\d-20\d\d|DSY)(?!\S)")
FACULTY_TITLE = re.compile(r"Faculty\s*\((Regular|Visiting)\)")
SCHOOL_TITLE = re.compile(r"^\s*(School of [A-Z][A-Za-z &]+)\s*$")


@dataclass(frozen=True)
class Fact:
    text: str           # self-describing sentence, safe to embed and to show as evidence
    table: str          # "faculty" or "intake"
    row: str            # row label, e.g. "Assistant Professor" or "B.Sc. (Data Science)"
    group: str          # e.g. "Faculty (Visiting)" or "2023-2024"
    values: dict        # column -> value ("Male", "Female", "Total" or "M", "F", "T")
    line: int = -1      # index of the source line in the layout text


def _nearest(center, options):
    return min(options, key=lambda o: abs(o[1] - center))


def _clean_label(label):
    label = re.sub(r"^School of\s+", "", label.strip())
    return re.sub(r"\s{2,}", " ", label).strip(" :.-")


def extract_facts(layout_text, context=""):
    """Return Fact objects for every recognised table row in the layout text."""
    facts = []
    mode = None
    columns = []          # faculty: [("Male", x), ("Female", x), ("Total", x)]
    years = []            # intake: [("2023-2024", x), ...]
    subcols = []          # intake: [("M", x), ("F", x), ("T", x)] per year group
    group = ""
    noun = "table value"
    for line_no, raw in enumerate(layout_text.splitlines()):
        line = raw.rstrip()
        if not line.strip():
            continue
        low = line.lower()
        if "intake capacity" in low:
            noun = "intake capacity"
        elif "enrolment" in low and not NUMERIC.search(line):
            noun = "enrolment"
        if re.search(r"Page\s+\d+\s+of\s+\d+", line) or "Annual Report" in line:
            mode = None                    # page footer ends any table
            continue
        m = FACULTY_TITLE.search(line)
        if m and not NUMERIC.search(line):
            group = f"Faculty ({m.group(1)})"
        words = {w.group(0): w.start() for w in re.finditer(r"\b(Male|Female|Total)\b", line)}
        if {"Male", "Female", "Total"} <= set(words) and not NUMERIC.search(line):
            mode = "faculty"
            columns = [(k, words[k] + len(k) / 2) for k in ("Male", "Female", "Total")]
            continue
        yrs = [(y.group(0), (y.start() + y.end()) / 2) for y in YEAR.finditer(line)]
        if yrs and not NUMERIC.search(line.replace(yrs[0][0], "")) and mode != "intake_rows":
            mode, years, subcols = "intake", yrs, []
            continue
        letters = [(t.group(0), (t.start() + t.end()) / 2)
                   for t in re.finditer(r"(?<!\S)[MFT](?!\S)", line)]
        if mode == "intake" and len(letters) >= 3 and not NUMERIC.search(line):
            subcols = letters
            mode = "intake_rows"
            continue
        if mode not in ("faculty", "intake_rows"):
            continue
        nums = list(NUMERIC.finditer(line))
        if not nums or nums[-1].end() < len(line.rstrip()):
            continue                       # rows end with their numbers
        label = _clean_label(line[: nums[0].start()])
        if not re.search(r"[A-Za-z]", label):
            continue
        if label.count("(") != label.count(")") or label[:1].islower() or label[:1] in ",:;-":
            continue                       # label broken by line wrapping: do not guess it
        if mode == "faculty":
            vals = {}
            for n in nums:
                col = _nearest((n.start() + n.end()) / 2, columns)[0]
                vals[col] = n.group(0)
            if vals and not _all_na(vals):
                facts.append(_fact_faculty(label, group, vals, context, line_no))
        else:
            vals = {}
            if not years or not subcols:
                continue
            for n in nums:
                c = (n.start() + n.end()) / 2
                year = _nearest(c, years)[0]
                letter = _nearest(c, subcols)[0]
                vals[(year, letter)] = n.group(0)
            by_year = {}
            for (year, letter), v in vals.items():
                by_year.setdefault(year, {})[letter] = v
            for year, cols in by_year.items():
                if year == "DSY" or _all_na({_NAMES.get(k, k): v for k, v in cols.items()}):
                    continue
                facts.append(_fact_intake(label, year, cols, context, line_no, noun))
    return facts


_NAMES = {"M": "Male", "F": "Female", "T": "Total"}


def _num(v):
    return "not reported" if v == "NA" else str(int(v))


def _values_text(vals):
    parts = []
    for key in ("Male", "Female", "Total"):
        if key in vals:
            parts.append(f"{key} {_num(vals[key])}")
    return ", ".join(parts)


def _arithmetic_note(vals):
    """Flag rows where Male + Female does not equal Total (values are kept, the note is added)."""
    keys = ("Male", "Female", "Total")
    if not all(k in vals for k in keys) or any(vals[k] == "NA" for k in keys):
        return ""
    if int(vals["Male"]) + int(vals["Female"]) == int(vals["Total"]):
        return ""
    return " Note: the source's Total does not equal Male + Female for this row."


def _all_na(vals):
    return all(v == "NA" for v in vals.values())


def _fact_faculty(label, group, vals, context, line_no=-1):
    text = f"{context + ', ' if context else ''}{group}, {label}: {_values_text(vals)}."
    text += _arithmetic_note(vals)
    return Fact(text=text, table="faculty", row=label, group=group, values=vals, line=line_no)


def _fact_intake(label, year, cols, context, line_no=-1, noun="table value"):
    vals = {_NAMES.get(k, k): v for k, v in cols.items()}
    text = (f"{context + ', ' if context else ''}{noun} {year}, {label}: "
            f"{_values_text(vals)}.") + _arithmetic_note(vals)
    return Fact(text=text, table="intake", row=label, group=year, values=vals, line=line_no)


def find_context(layout_text):
    """First heading line of the form 'School of X' (no numbers on the line)."""
    for line in layout_text.splitlines():
        m = SCHOOL_TITLE.match(line)
        if m:
            return m.group(1).strip()
    return ""


def prose_without_tables(layout_text, facts):
    """Layout text with every line that produced a table fact removed.

    Table numbers then appear only inside their labelled facts, so ordinary prose chunks
    cannot place a figure next to the wrong row or header.
    """
    used = {f.line for f in facts}
    kept = [l for i, l in enumerate(layout_text.splitlines()) if i not in used]
    return "\n".join(kept)
