import pytest

from t1eval.textmatch import citations, fold, groups_match, has_number, match_alt, number_script


@pytest.mark.parametrize(
    "text,target",
    [
        ("The fee is Tk 12,750.", "12750"),
        ("ফি ১২,৭৫০ টাকা", "12750"),
        ("starts at 9:30 am", "930"),
        ("call 01712-345678 now", "01712345678"),
        ("Tk 1,25,00,000", "12500000"),
        ("minimum CGPA 2.25", "2.25"),
        ("on 05th September", "5"),
        ("৫ সেপ্টেম্বর", "05"),
        ("a CGPA of 3.50", "3.5"),
        # Found in the P0 audit: times and ranges were joined into one number.
        ("from 9:00 AM to 4:00 PM", "9"),
        ("from 9:00 AM to 4:00 PM", "4"),
        ("সকাল ৯:০০টা থেকে বিকেল ৪:০০টা", "9"),
        ("২২-২৫ আগস্ট ২০২৬", "22"),
        ("22-25 August", "25"),
    ],
)
def test_has_number_matches(text, target):
    assert has_number(text, target)


@pytest.mark.parametrize(
    "text,target",
    [
        ("in 2025", "5"),
        ("15 students", "5"),
        ("Tk 1,500", "500"),
        ("CGPA 3.5", "3"),
        ("room 12030", "1203"),
    ],
)
def test_has_number_rejects_partial_numbers(text, target):
    assert not has_number(text, target)


def test_number_script():
    assert number_script("৳ ৩,৪৫০", "3450") == {"bn"}
    assert number_script("Tk 3,450", "3450") == {"latin"}


def test_match_alt_text_is_folded():
    assert match_alt("The exam is in SEPTEMBER 2026", "September 2026")
    assert fold("  A\nB ") == "a b"


def test_groups_require_every_group():
    ok, hits = groups_match("৫ সেপ্টেম্বর", [["5"], ["সেপ্টেম্বর", "September"]])
    assert ok and hits == [True, True]
    ok, hits = groups_match("5 August", [["5"], ["সেপ্টেম্বর", "September"]])
    assert not ok and hits == [True, False]


def test_citations_parse_latin_and_bangla_digits():
    assert citations("Done [1]. Also [২], and [3, 4].") == {1, 2, 3, 4}
    assert citations("no markers") == set()


def test_typographic_apostrophes_fold():
    assert fold("I can’t help") == fold("I can't help")


@pytest.mark.parametrize(
    "text,want,how",
    [
        ("9 eggs x $2 = 18\nAnswer: 18", "18", "marker"),
        ("**Answer:** $1,250", "1250", "marker"),
        ("৯ × ২ = ১৮\nAnswer: ১৮", "18", "marker"),
        ("উত্তর: ৪২", "42", "marker"),
        ("First 3, then 5, so 8 in total.", "8", "last_number"),
        ("Answer: -3.5 degrees", "-3.5", "marker"),
        ("no digits here", None, "none"),
    ],
)
def test_final_number(text, want, how):
    from t1eval.scorers import final_number

    assert final_number(text) == (want, how)
