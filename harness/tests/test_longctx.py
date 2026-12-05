from t1eval import longctx
from t1eval.items import Item


def _item(needles, lang="en"):
    return Item(
        id=f"lc-test-{lang}", pair="lc-test", suite="long_context", kind="single", lang=lang,
        style="haystack", question="What is the access code for the archive room?", scorer="needle",
        expect={"nominal_tokens": 100, "needles": needles, "haystack_sha256": "x", "haystack_chars": 5000},
    )


def test_found_codes_folds_digits_and_separators():
    needles = [{"code": "QX-4931"}, {"code": "AB-1234"}]
    assert longctx.found_codes("The code is QX 4931.", needles) == [True, False]
    assert longctx.found_codes("কোড QX-৪৯৩১ এবং ab1234", needles) == [True, True]


def test_prompt_places_needles_by_depth_and_logs_short(monkeypatch):
    text = " ".join(f"Sentence number {i} is here." for i in range(400))
    monkeypatch.setattr(longctx, "haystack", lambda lang: (text, "x"))
    needles = [{"depth": 0.1, "place": "archive room", "code": "QX-4931"},
               {"depth": 0.9, "place": "server room", "code": "AB-1234"}]
    messages, meta = longctx.prompt(_item(needles))
    user = messages[1]["content"]
    assert user.index("QX-4931") < user.index("AB-1234")
    assert 0.05 < meta["depths"]["QX-4931"] < 0.2 and 0.8 < meta["depths"]["AB-1234"] < 0.97
    assert "QX-4931" not in meta["log_messages"][1]["content"]  # log view holds no haystack
    assert len(meta["log_messages"][1]["content"]) < 400
