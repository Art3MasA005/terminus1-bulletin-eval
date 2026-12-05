from t1eval.detect import bn_issues, diagnose, repetition, script_share, stop_class


def test_tail_loop_is_detected():
    text = "The answer is 5. " + "I will check again. " * 6
    assert repetition(text)["loop"]
    assert stop_class("length", text) == "repetition"


def test_normal_text_is_not_a_loop():
    text = "The final examinations start on 5 September 2026 [1]. Bring your admit card [1]."
    assert not repetition(text)["loop"]
    assert stop_class("stop", text) == "normal"
    assert stop_class("length", text) == "token_cap"


def test_stop_class_error_and_empty():
    assert stop_class(None, "", error="timeout") == "error"
    assert stop_class("stop", "   ") == "empty"


def test_script_share():
    assert script_share("পরীক্ষা শুরু", "bn") == 1.0
    assert 0 < script_share("পরীক্ষা exam", "bn") < 1
    assert script_share("123 !", "bn") is None


def test_bn_issues():
    assert bn_issues("পরীক্ষা শুরু হবে") == []
    assert "dotted_circle" in bn_issues("ক◌")
    assert any(i.startswith("sign_at_word_start") for i in bn_issues("পরী িক্ষা"))


def test_diagnose_adds_bangla_fields_only_for_bn():
    assert "bn_share" in diagnose("পরীক্ষা", "stop", "bn")
    assert "bn_share" not in diagnose("exam", "stop", "en")
