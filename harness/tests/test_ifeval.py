import pytest

from t1eval.ifeval import CHECKS, check_all


def c(cid, **kw):
    return {"id": cid, "kwargs": kw}


@pytest.mark.parametrize(
    "text,checks,want",
    [
        ("* a\n* b\n* c", [c("detectable_format:number_bullet_lists", num_bullets=3)], True),
        ("* a\n* b", [c("detectable_format:number_bullet_lists", num_bullets=3)], False),
        ("<<নোটিশ>>\nগ্রন্থাগার আগে বন্ধ হবে।", [c("detectable_format:title"), c("bn:script", min_share=0.9)], True),
        ("The library closes early.", [c("bn:script", min_share=0.9)], False),
        ("ধন্যবাদ স্যার। আর কোনো প্রশ্ন আছে?", [c("startend:end_checker", end_phrase="আর কোনো প্রশ্ন আছে?")], True),
        ("এক দুই তিন", [c("bn:words", relation="less than", num_words=4)], True),
        ("২১ ফেব্রুয়ারি ১৯৫২", [c("bn:digits")], True),
        ("21 ফেব্রুয়ারি ১৯৫২", [c("bn:digits")], False),
        ("a\n\n***\n\nb", [c("length_constraints:number_paragraphs", num_paragraphs=2)], True),
        ('```json\n{"a": 1}\n```', [c("detectable_format:json_format")], True),
        ("Here you go: {\"a\": 1}", [c("detectable_format:json_format")], False),
        ("Hello.\nP.S. bring goggles", [c("detectable_content:postscript", postscript_marker="P.S.")], True),
        ("this is *one* and *two*", [c("detectable_format:number_highlighted_sections", num_highlights=2)], True),
        ("no commas here", [c("punctuation:no_comma")], True),
        ("one, two", [c("punctuation:no_comma")], False),
        ("all lower case text", [c("change_case:english_lowercase")], True),
    ],
)
def test_checks(text, checks, want):
    assert all(check_all(text, checks)) is want


def test_every_check_id_is_namespaced():
    assert all(":" in k for k in CHECKS)
