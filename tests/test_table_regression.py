"""Regression tests for the Visiting Assistant Professor question.

Question: How many Assistant Professors are listed under Faculty (Visiting), and what are
the male, female and total counts?
Expected (SSPU Annual Report 2023-24, printed page 111 = PDF page 115): Male 3, Female 3, Total 6.
Wrong answer observed in the V1 build: Male 3, Female 8, Total 11.

These tests run on text extracted from the real page (tests/fixtures/sspu_p115_layout.txt).
They check the table extraction stage. They do not test the language model's wording.
"""
from pathlib import Path

from athena.tables import extract_facts, find_context

FIXTURE = Path(__file__).parent / "fixtures" / "sspu_p115_layout.txt"


def _facts():
    text = FIXTURE.read_text(encoding="utf-8")
    return extract_facts(text, find_context(text))


def _find(table_group, row):
    hits = [f for f in _facts() if f.group == table_group and f.row == row]
    assert len(hits) == 1, f"expected exactly one fact for {table_group} / {row}, got {len(hits)}"
    return hits[0]


def _ints(values):
    return {k: int(v) for k, v in values.items()}


def test_visiting_assistant_professor_counts_are_exact():
    fact = _find("Faculty (Visiting)", "Assistant Professor")
    assert _ints(fact.values) == {"Male": 3, "Female": 3, "Total": 6}


def test_visiting_fact_sentence_states_the_expected_answer():
    fact = _find("Faculty (Visiting)", "Assistant Professor")
    assert "Faculty (Visiting), Assistant Professor: Male 3, Female 3, Total 6." in fact.text


def test_wrong_v1_figures_do_not_appear_in_visiting_facts():
    for f in _facts():
        if f.group == "Faculty (Visiting)":
            assert "Female 8" not in f.text and "Total 11" not in f.text
            assert 11 not in [int(v) for v in f.values.values() if v != "NA"]


def test_regular_block_is_kept_separate_from_visiting_block():
    regular = _find("Faculty (Regular)", "Assistant Professor")
    assert _ints(regular.values) == {"Male": 4, "Female": 3, "Total": 8}
    assert all(f.group != "Faculty (Visiting)" or f.row != "Assistant Professor" or f.values != regular.values
               for f in _facts())


def test_regular_professor_row_is_male_one_not_a_total():
    fact = _find("Faculty (Regular)", "Professor")
    assert _ints(fact.values) == {"Male": 1}


def test_intake_rows_match_printed_table():
    expected = {
        ("2023-2024", "B.Sc. (Data Science)"): {"Male": 37, "Female": 23, "Total": 60},
        ("2022-2023", "B.Sc. (Data Science)"): {"Male": 42, "Female": 28, "Total": 70},
        ("2023-2024", "M.Sc. (Data Science)"): {"Male": 22, "Female": 10, "Total": 32},
        ("2022-2023", "M.Sc. (Data Science)"): {"Male": 30, "Female": 11, "Total": 41},
    }
    for (year, row), counts in expected.items():
        fact = _find(year, row)
        assert _ints(fact.values) == counts


def test_footer_and_prose_are_not_turned_into_facts():
    for f in _facts():
        assert "Page" not in f.text and "Annual Report" not in f.text
        assert "19th" not in f.text and "Dignitaries" not in f.text


def test_v4_prose_never_carries_regular_and_visiting_figures_together():
    """The V1 defect: one prose chunk held both Assistant Professor rows (04 03 8 and 03 03 6)."""
    import re
    from athena.tables import prose_without_tables

    text = FIXTURE.read_text(encoding="utf-8")
    prose = prose_without_tables(text, extract_facts(text, find_context(text)))
    flat = re.sub(r"\s+", " ", prose)
    assert "04 03 8" not in flat and "03 03 6" not in flat
    assert "Assistant Professor 04" not in flat and "Assistant Professor 03" not in flat


def test_printed_regular_total_inconsistency_is_flagged_not_hidden():
    """Printed regular Assistant Professor row is Male 4 + Female 3 but Total 8. Keep the value, flag it."""
    fact = _find("Faculty (Regular)", "Assistant Professor")
    assert "does not equal Male + Female" in fact.text
    assert _ints(fact.values)["Total"] == 8
    clean = _find("Faculty (Visiting)", "Assistant Professor")
    assert "does not equal" not in clean.text
