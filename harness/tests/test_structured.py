from t1eval.items import Item
from t1eval.scorers import parse_json_reply, s_json_extract


def _item():
    return Item(
        id="js-x-bn", pair="js-x", suite="structured", kind="extract", lang="bn", style="plain",
        question="q", scorer="json_extract",
        expect={"keys": ["event", "date", "fee_tk", "chief_guest"],
                "values": {"event": ["science fair", "বিজ্ঞান মেলা"], "date": "2026-03-14",
                           "fee_tk": 750, "chief_guest": None}},
    )


def test_parse_strict_and_fenced():
    assert parse_json_reply('{"a": 1}') == ({"a": 1}, True)
    assert parse_json_reply('```json\n{"a": 1}\n```') == ({"a": 1}, False)
    assert parse_json_reply('Here it is: {"a": 1} done') == ({"a": 1}, False)
    assert parse_json_reply("no json") == (None, False)


def test_json_extract_values():
    good = '{"event": "বার্ষিক বিজ্ঞান মেলা", "date": "2026-03-14", "fee_tk": 750, "chief_guest": null}'
    assert s_json_extract(_item(), good)["passed"] is True
    # Bangla numeral string instead of an integer is a type error.
    bad = '{"event": "বিজ্ঞান মেলা", "date": "2026-03-14", "fee_tk": "৭৫০", "chief_guest": null}'
    r = s_json_extract(_item(), bad)
    assert r["passed"] is False and r["detail"]["values"]["fee_tk"] is False
    # An invented value where the notice states nothing.
    inv = '{"event": "science fair", "date": "2026-03-14", "fee_tk": 750, "chief_guest": "Dr. X"}'
    assert s_json_extract(_item(), inv)["passed"] is False
    extra = '{"event": "science fair", "date": "2026-03-14", "fee_tk": 750, "chief_guest": null, "x": 1}'
    assert s_json_extract(_item(), extra)["detail"]["keys_ok"] is False
