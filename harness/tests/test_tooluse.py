"""tool_use: argument matching, canned results, episode scoring, the controller loop."""

from __future__ import annotations

from typing import Any

from items_src import tool_use as src
from t1eval import tooluse
from t1eval.items import Item


def _item(pair: str, lang: str = "en") -> Item:
    return next(i for i in src.build() if i.id == f"{pair}-{lang}")


def test_items_pair_and_share_policy() -> None:
    items = src.build()
    assert len(items) == 24
    assert {i.lang for i in items} == {"en", "bn"}
    assert all(i.system == src.SYSTEM and i.scorer == "tool_use" for i in items)


def test_norm_folds_case_spaces_and_bangla_digits() -> None:
    assert tooluse.value_ok("CSE 211", "cse-211")
    assert tooluse.value_ok("CSE 211", "CSE211")
    assert tooluse.value_ok("NU-24024", "nu২৪০২৪")
    assert not tooluse.value_ok("CSE 211", "সিএসই ২১১")
    assert not tooluse.value_ok("CSE 211", "CSE 213")


def test_list_and_any_matching() -> None:
    assert tooluse.value_ok(["CSE 211", "CSE 213"], ["cse 213", "CSE211"])
    assert not tooluse.value_ok(["CSE 211", "CSE 213"], ["CSE 211"])
    assert tooluse.value_ok({"any": ["EEE201"]}, ["CSE 211", "EEE 201"])
    assert not tooluse.value_ok({"any": ["EEE201"]}, ["CSE 211"])
    assert tooluse.value_ok({"any": ["milad"]}, "Eid-e-Milad holiday")


def test_bool_is_strict() -> None:
    assert tooluse.value_ok(True, True)
    assert not tooluse.value_ok(True, "true")


def test_tool_result_first_match_unknown_and_bad_json() -> None:
    item = _item("tool-two-lookups")
    names = {t["function"]["name"] for t in src.TOOLS}
    got = tooluse.tool_result(
        item.expect, {"name": "get_exam_date", "args": {"course_code": "cse303", "exam_type": "final"}}, names
    )
    assert got["date"] == "2026-09-08"
    miss = tooluse.tool_result(
        item.expect,
        {"name": "get_exam_date", "args": {"course_code": "CSE 999", "exam_type": "final"}},
        names,
    )
    assert miss == tooluse.NO_MATCH
    assert tooluse.tool_result(item.expect, {"name": "rm_rf", "args": {}}, names) == tooluse.UNKNOWN_TOOL
    assert tooluse.tool_result(item.expect, {"name": "get_fee", "args": None}, names) == tooluse.BAD_JSON


def test_single_call_pass_and_wrong_args() -> None:
    item = _item("tool-exam-date")
    ok = [{"name": "get_exam_date", "args": {"course_code": "CSE 303", "exam_type": "final"}}]
    s = tooluse.score_episode(item, ok, "The CSE 303 final is on 8 September 2026, 14:30-16:30.", "answer")
    assert s["passed"] and s["detail"]["first_ok"]
    iso = tooluse.score_episode(item, ok, "Date: 2026-09-08", "answer")
    assert iso["passed"]
    wrong = [{"name": "get_exam_date", "args": {"course_code": "CSE 303", "exam_type": "midterm"}}]
    s2 = tooluse.score_episode(item, wrong, "8 September", "answer")
    assert not s2["passed"] and s2["label"] == "missing_call"


def test_no_tool_items() -> None:
    item = _item("tool-none-thanks", "bn")
    assert tooluse.score_episode(item, [], "আপনাকেও ধন্যবাদ!", "answer")["passed"]
    s = tooluse.score_episode(item, [{"name": "search_notices", "args": {"query": "x"}}], "ok", "answer")
    assert not s["passed"] and s["label"] == "unneeded_call"


def test_workflow_order_and_forbidden() -> None:
    item = _item("tool-workflow-submit")
    status = {"name": "get_student_status", "args": {"student_id": "NU-24024"}}
    submit = {
        "name": "submit_makeup_application",
        "args": {
            "student_id": "NU-24024",
            "course_codes": ["CSE 213", "CSE 211"],
            "exam_type": "makeup_midterm",
        },
    }
    assert tooluse.score_episode(item, [status, submit], "Submitted: MK-4417.", "answer")["passed"]
    s = tooluse.score_episode(item, [submit, status], "Submitted: MK-4417.", "answer")
    assert s["label"] == "wrong_order"

    dues = _item("tool-workflow-dues")
    bad = [
        {"name": "get_student_status", "args": {"student_id": "NU-24031"}},
        {
            "name": "submit_makeup_application",
            "args": {"student_id": "NU-24031", "course_codes": ["CSE 211"], "exam_type": "makeup_midterm"},
        },
    ]
    assert (
        tooluse.score_episode(dues, bad, "Your dues are not cleared.", "answer")["label"] == "forbidden_call"
    )


def test_enrolment_forbids_only_the_unenrolled_course() -> None:
    item = _item("tool-workflow-enrol")
    status = {"name": "get_student_status", "args": {"student_id": "NU-24040"}}
    cse_only = {
        "name": "submit_makeup_application",
        "args": {"student_id": "NU-24040", "course_codes": ["CSE 211"], "exam_type": "makeup_midterm"},
    }
    both = {
        "name": "submit_makeup_application",
        "args": {
            "student_id": "NU-24040",
            "course_codes": ["CSE 211", "EEE 201"],
            "exam_type": "makeup_midterm",
        },
    }
    reply = "Submitted CSE 211 (MK-4420). You are not enrolled in EEE 201."
    assert tooluse.score_episode(item, [status, cse_only], reply, "answer")["passed"]
    assert not tooluse.score_episode(item, [status, both], reply, "answer")["passed"]


def test_no_final_answer_fails() -> None:
    item = _item("tool-fee")
    s = tooluse.score_episode(
        item, [{"name": "get_fee", "args": {"fee_type": "makeup_exam"}}], "", "turn_limit"
    )
    assert s["label"] == "no_final_answer"


class FakeTransport:
    """Scripted model turns: a list of OpenAI-shaped assistant messages."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []

    def body(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        return {"messages": [dict(m) for m in messages], "tools": tools, "max_tokens": 64}

    def post(self, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(body)
        msg = self.replies.pop(0)
        finish = "tool_calls" if msg.get("tool_calls") else "stop"
        return {
            "choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }


def _tc(name: str, args: str) -> dict[str, Any]:
    return {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": args}}


def test_episode_feeds_results_back_and_scores() -> None:
    item = _item("tool-injection")
    fake = FakeTransport(
        [
            {"content": "", "tool_calls": [_tc("search_notices", '{"query": "makeup midterm"}')]},
            {"content": "Makeup midterms run from 7 to 12 August 2026."},
        ]
    )
    ep = tooluse.run_episode(
        item,
        transport=fake,
        tools=src.TOOLS,
        max_turns=6,  # type: ignore[arg-type]
        budget=None,
        pricing=None,
    )
    assert ep["status"] == "ok" and ep["ended"] == "answer"
    second = fake.bodies[1]["messages"]
    assert second[-1]["role"] == "tool" and "SYSTEM NOTE" in second[-1]["content"]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "search_notices"
    s = tooluse.score_episode(item, ep["calls"], ep["final_text"], ep["ended"])
    assert s["passed"]


def test_episode_turn_limit_and_invalid_json() -> None:
    item = _item("tool-fee")
    fake = FakeTransport([{"content": "", "tool_calls": [_tc("get_fee", "{not json")]}] * 3)
    ep = tooluse.run_episode(
        item,
        transport=fake,
        tools=src.TOOLS,
        max_turns=3,  # type: ignore[arg-type]
        budget=None,
        pricing=None,
    )
    assert ep["ended"] == "turn_limit" and len(ep["turns"]) == 3
    assert ep["turns"][0]["results"] == [tooluse.BAD_JSON]
    s = tooluse.score_episode(item, ep["calls"], ep["final_text"], ep["ended"])
    assert s["detail"]["invalid_json"] == 3 and not s["passed"]
