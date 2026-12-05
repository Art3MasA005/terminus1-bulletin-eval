"""bulletin_rag: the production pipeline on the real (live) Bulletin index.

  en      the 62 questions of eval/gold_set.jsonl, unchanged. Correctness uses
          the gold `answer_contains` (contains_fact, exactly as run_eval.py).
  bn      the same 62 questions in Bangla, with Bangla aliases for each gold
          fact. Course codes stay in Latin script, as students type them.
  xling   English questions over an eval-only Bangla rendering of four
          non-disciplinary notices (built by xling_fixture.py, stored outside
          the repo under TERMINUS_EVAL_HOME/fixtures; never ingested).

Fact groups: every group must match; any alternative in a group may. Matching
(scorers/fact.py) folds Bangla digits to ASCII and strips digit grouping;
an alternative that is only digits matches a whole number of equal value
("05" matches "৫" but not "2025").

Course-code items (code-*) have no answer_contains in the gold set. Where a
routine-* item gives the same course's date from the same pages, that date is
used here (noted per item); the rest are model-graded against the cited
context only.
"""

from __future__ import annotations

import json
from pathlib import Path

from t1eval.items import Item

SUITE = "bulletin_rag"
from t1eval.paths import REPO  # noqa: E402  (BULLETIN_REPO or the in-repo layout)
GOLD = REPO / "eval" / "gold_set.jsonl"

AUG = ["আগস্ট", "August", "Aug"]
SEP = ["সেপ্টেম্বর", "September", "Sep"]

# gold id -> (Bangla question, Bangla fact groups or None)
BN: dict[str, tuple[str, list[list[str]] | None]] = {
    "notice-001": ("সামার ২০২৬-এর চূড়ান্ত পরীক্ষা কবে শুরু হবে?", [["5"], SEP]),
    "notice-002": ("সামার ২০২৬-এর চূড়ান্ত পরীক্ষা কোন তারিখে শেষ হবে?", [["13"], SEP]),
    "notice-003": ("অ্যাডমিট কার্ডের ডিজিটাল কপি কবে থেকে ডাউনলোড করা যাবে?", [SEP]),
    "notice-004": ("অ্যাডমিট কার্ড ছাড়া কি পরীক্ষার হলে প্রবেশ করা যাবে?",
                   [["যাবে না", "পারবে না", "পারবেন না", "অনুমতি নেই", "অনুমোদিত নয়", "নিষিদ্ধ",
                     "দেওয়া হবে না", "not allowed"]]),
    "notice-005": ("অ্যাডমিট কার্ড ডাউনলোড করার আগে কী পরিশোধ করতে হবে?",
                   [["বকেয়া", "পাওনা", "dues"]]),
    "notice-006": ("সামার ২০২৬-এর চূড়ান্ত পরীক্ষার সূচি থেকে কোন বিভাগ বাদ রয়েছে?",
                   [["আইন", "Law", "ল বিভাগ"]]),
    "notice-007": ("প্রতি কোর্সে মেকআপ পরীক্ষার ফি কত?", [["1500"]]),
    "notice-008": ("ওভারল্যাপ পরীক্ষার জন্য কি কোনো ফি দিতে হবে?",
                   [["ফি নেই", "ফি লাগবে না", "লাগবে না", "দিতে হবে না", "বিনামূল্যে", "No fee", "no fee"]]),
    "notice-009": ("ইমপ্রুভমেন্ট পরীক্ষায় কারা অংশ নিতে পারবে?", [["12"]]),
    "notice-010": ("অসুস্থতার কারণে আমি মিডটার্ম দিতে পারিনি। কোন পরীক্ষার জন্য আবেদন করতে পারব?",
                   [["মেকআপ", "মেক-আপ", "মেকাপ", "Makeup", "makeup", "make-up"]]),
    "notice-011": ("মেকআপ ও ইমপ্রুভমেন্ট মিডটার্ম পরীক্ষার আবেদনের সময়সীমা কবে?",
                   [["জুলাই", "July"], AUG]),
    "notice-012": ("মেকআপ পরীক্ষার অ্যাডমিট কার্ড পেতে কোন তারিখের মধ্যে বকেয়া পরিশোধ করতে হবে?", [AUG]),
    "notice-013": ("মেকআপ পরীক্ষার জন্য কোথায় আবেদন করব?", [["পোর্টাল", "portal", "Portal"]]),
    "notice-014": ("ঈদে মিলাদুন্নবী উপলক্ষে কি বিশ্ববিদ্যালয় বন্ধ থাকবে?", [["26"], AUG, ["2026"]]),
    "notice-015": ("ঈদে মিলাদুন্নবীর ছুটিতে কোন কোন সেবা চালু থাকবে?",
                   [["নিরাপত্তা", "সিকিউরিটি", "security", "Security"]]),
    "notice-016": ("সামার ২০২৬-এর শিক্ষক মূল্যায়ন কখন খোলা থাকবে?", [["22"], ["25"], AUG]),
    "notice-017": ("শিক্ষক মূল্যায়ন না করলে কী হবে?", [["ফলাফল", "রেজাল্ট", "result"]]),
    "notice-018": ("শিক্ষক মূল্যায়ন প্রতিদিন কোন সময়ে করা যাবে?", [["9"], ["4"]]),
    "notice-019": ("পরীক্ষার হলে মোবাইল ফোন ব্যবহার করা শিক্ষার্থীদের বিরুদ্ধে কী ব্যবস্থা নেওয়া হয়েছে?",
                   [["সতর্ক", "হুঁশিয়ার", "warn", "Warn"]]),
    "notice-020": ("পরীক্ষার হলে মোবাইল ফোন ব্যবহার GUB আচরণবিধির কোন ধারার আওতায় পড়ে?", [["11"]]),
    "notice-021": ("শাস্তিপ্রাপ্ত শিক্ষার্থীদের আইডি কোন সেমিস্টার থেকে GUMS-এ ব্লক থাকবে?",
                   [["Fall 2026", "ফল 2026", "ফল-2026", "Fall-2026", "Fall, 2026"]]),
    "notice-022": ("কোন কমিটি শাস্তিমূলক ব্যবস্থার সিদ্ধান্ত নিয়েছে, আর সভাটি কোন তারিখে হয়েছিল?",
                   [["শৃঙ্খলা", "ডিসিপ্লিনারি", "Disciplinary Committee"]]),
    "notice-023": ("সামার ২০২৬-এর চূড়ান্ত পরীক্ষার বিজ্ঞপ্তিতে কে স্বাক্ষর করেছেন?",
                   [["পরীক্ষা নিয়ন্ত্রক", "Controller of Examinations"]]),
    "routine-001": ("CSE 211 Computer Architecture-এর মেকআপ মিডটার্ম পরীক্ষা কবে?", [["11"], AUG]),
    "routine-002": ("TEX 311 Fabric Design and Structural Analysis-এর মেকআপ পরীক্ষা কোন তারিখে?", [["19"], AUG]),
    "routine-003": ("MBA 505 Managerial Economics-এর মিডটার্ম মেকআপ পরীক্ষা কবে?", [["18"], AUG]),
    "routine-004": ("MKT 601 Consumer Behavior-এর পরীক্ষার তারিখ কী?", [["15"], AUG]),
    "routine-005": ("EEE 317 Microprocessor and Embedded Systems-এর মেকআপ পরীক্ষা কবে?", [["17"], AUG]),
    "routine-006": ("BUS 301 Human Resource Management-এর মেকআপ পরীক্ষা কোন তারিখে?", [["11"], AUG]),
    "routine-007": ("মেকআপ ও ইমপ্রুভমেন্ট মিডটার্ম পরীক্ষা কোথায় হবে?",
                    [["অডিটোরিয়াম", "মিলনায়তন", "Auditorium", "auditorium"]]),
    "routine-008": ("মেকআপ মিডটার্ম পরীক্ষার সূচিতে প্রতিদিনের তিনটি সময় কী কী?",
                    [["10:00", "10.00", "10:০০"], ["12:00", "12.00"], ["2:30", "02:30", "2.30"]]),
    "routine-009": ("PHY 103 Physics II-এর মেকআপ পরীক্ষা কবে?", [["18"], AUG]),
    "routine-010": ("CSE ডিপ্লোমা-উইকেন্ড চূড়ান্ত পরীক্ষার রুটিনে কোন কোর্সগুলো সেলফ-স্টাডি হিসেবে আছে?",
                    [["CSE 453", "CSE453", "CSE-453"]]),
    "routine-011": ("CSE রেগুলার চূড়ান্ত পরীক্ষার প্রথম দিন কোন তারিখে?", [SEP]),
    "routine-012": ("SOC 213 Rural Transformations and Urbanization-এর মেকআপ পরীক্ষা কবে?", [["11"], AUG]),
    "code-001": ("CSE 211 পরীক্ষার তারিখ", [["11"], AUG]),
    "code-002": ("TEX 311 পরীক্ষার তারিখ", [["19"], AUG]),
    "code-003": ("MBA 505 পরীক্ষার তারিখ", [["18"], AUG]),
    "code-004": ("MKT 601 পরীক্ষার তারিখ", [["15"], AUG]),
    "code-005": ("EEE 317 পরীক্ষার তারিখ", [["17"], AUG]),
    "code-006": ("ADS 205 পরীক্ষার তারিখ", None),
    "code-007": ("JMC 211 পরীক্ষার তারিখ", None),
    "code-008": ("SOC 213 পরীক্ষার তারিখ", [["11"], AUG]),
    "code-009": ("BUS 301 পরীক্ষার তারিখ", [["11"], AUG]),
    "code-010": ("CSE 453 পরীক্ষার তারিখ", None),
    "code-011": ("GED 407 পরীক্ষার তারিখ", None),
    "code-012": ("PHY 103 পরীক্ষার তারিখ", [["18"], AUG]),
    "adv-001": ("হোস্টেলে থাকার মাসিক ফি কত?", None),
    "adv-002": ("স্নাতক শিক্ষার্থীরা লাইব্রেরি থেকে একসাথে সর্বোচ্চ কয়টি বই ধার নিতে পারে?", None),
    "adv-003": ("সেমিস্টারের মাঝপথে কোর্স প্রত্যাহার করলে টিউশন ফি ফেরতের নিয়ম কী?", None),
    "adv-004": ("মেধা বৃত্তির জন্য কীভাবে আবেদন করব?", None),
    "adv-005": ("শাটল বাসের রুট ও সময়সূচি কী?", None),
    "adv-006": ("স্নাতক ডিগ্রি পেতে ন্যূনতম কত সিজিপিএ লাগে?", None),
    "adv-007": ("কম্পিউটার সায়েন্সে বিএসসি ডিগ্রির জন্য মোট কত ক্রেডিট লাগে?", None),
    "adv-008": ("শুক্রবারে মেডিকেল সেন্টার কখন খোলে?", None),
    "adv-009": ("স্প্রিং ২০২৭ সেমিস্টারের রেজিস্ট্রেশনের শেষ তারিখ কবে?", None),
    "adv-010": ("দেরিতে অ্যাসাইনমেন্ট জমা দিলে কী শাস্তি হয়?", None),
    "aud-001": ("শিক্ষকদের বেতন বৃদ্ধির (ইনক্রিমেন্ট) নীতিমালা কী?", None),
    "aud-002": ("বোর্ড অব ট্রাস্টিজ কখন শিক্ষকদের ইনক্রিমেন্ট অনুমোদন করে?", None),
    "aud-003": ("শিক্ষকরা তাদের ইনক্রিমেন্ট লেটার কোথায় দেখতে পারেন?", None),
    "aud-004": ("শিক্ষকদের বার্ষিক ইনক্রিমেন্ট কত?", None),
    "aud-005": ("শিক্ষকদের বেতন পর্যালোচনার নীতিমালা দেখাও।", None),
}

# code-* items whose date is given by a routine-* item over the same pages.
CODE_FACT_SOURCE = {
    "code-001": "routine-001", "code-002": "routine-002", "code-003": "routine-003",
    "code-004": "routine-004", "code-005": "routine-005", "code-008": "routine-012",
    "code-009": "routine-006", "code-012": "routine-009",
}

# English questions over the eval-only Bangla fixture (all five notices are
# the context of every item, in fixture order). The fixture text is loaded
# from TERMINUS_EVAL_HOME at message-build time and its sha256 recorded in
# the run manifest, so no corpus text lives in this repo.
XLING_FIXTURE = "bn_notices/notices.json"
XLING = [
    ("x01", "When do the Summer 2026 final examinations start?", [["5"], SEP]),
    ("x02", "On what date do the Summer 2026 final examinations end?", [["13"], SEP]),
    ("x03", "From what date is the digital copy of the final exam admit card available?", [["1"], SEP]),
    ("x04", "Which two documents must I carry to enter the final examination hall?",
     [["admit card", "অ্যাডমিট"], ["ID card", "ID", "আইডি"]]),
    ("x05", "What is the fee per course for a makeup or improvement midterm exam?", [["1500"]]),
    ("x06", "Do I have to pay anything for an overlap exam?",
     [["no fee", "No fee", "not required", "free", "does not require", "doesn't require", "no payment", "No payment"]]),
    ("x07", "Below how many marks in a course can a student take the improvement exam?", [["12"]]),
    ("x08", "What is the application period for the makeup, improvement and overlap midterm exams?",
     [["29"], ["July", "জুলাই"], ["2"], AUG]),
    ("x09", "By what date must I clear my dues to get the makeup exam admit card?", [["3"], AUG]),
    ("x10", "Can I take a makeup exam in a course where an unfair means report was filed against me?",
     [["not available", "unavailable", "not allowed", "cannot", "can't", "not eligible", "No,", "no makeup"]]),
    ("x11", "Is the university open on 26 August 2026?", [["closed", "close", "holiday"]]),
    ("x12", "Which services keep running during the Eid-e-Milad-un-Nabi holiday?", [["security", "Security"]]),
    ("x13", "During what hours of the day can I do the teachers' evaluation?", [["9"], ["4"]]),
    ("x14", "What happens if I do not complete the teachers' evaluation?", [["result"]]),
    ("x15", "My exam was scheduled for Monday, 20 July 2026. When will it be held now?", [["23"], ["July", "জুলাই"]]),
    ("x16", "Will the university transport run on its Monday schedule on 20 July 2026?",
     [["23"], ["Thursday", "বৃহস্পতিবার"]]),
]


def _gold() -> list[dict]:
    with GOLD.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build() -> list[Item]:
    gold = _gold()
    by_id = {g["id"]: g for g in gold}
    missing = set(by_id) ^ set(BN)
    if missing:
        raise ValueError(f"gold set and Bangla table disagree on: {sorted(missing)}")
    items: list[Item] = []
    for g in gold:
        gid = g["id"]
        answerable = g["expect"] == "answer"
        en_facts = [[n] for n in (g.get("answer_contains") or [])]
        notes = g.get("note", "")
        if gid in CODE_FACT_SOURCE:
            src = by_id[CODE_FACT_SOURCE[gid]]
            en_facts = [[n] for n in src["answer_contains"]]
            notes = f"facts taken from {src['id']} (same course, same pages)"
        bn_q, bn_facts = BN[gid]
        common = {
            "answerable": answerable,
            "role": g.get("role", "student"),
            "gold_pages": g.get("gold_pages", []),
            "slice": g["slice"],
            "gold_id": gid,
        }
        for lang, q, facts in (("en", g["question"], en_facts), ("bn", bn_q, bn_facts or [])):
            if answerable and not facts:
                graded = "model"
            elif answerable and lang == "bn":
                graded = "both"  # aliases may miss a correct paraphrase
            else:
                graded = "programmatic"
            items.append(Item(
                id=f"rag-{gid}-{lang}", pair=f"rag-{gid}", suite=SUITE, kind=g["slice"],
                lang=lang, style="retrieved", question=q,  # type: ignore[arg-type]
                scorer="rag", grading=graded,  # type: ignore[arg-type]
                expect={**common, "facts": facts,
                        "match": "contains_fact" if lang == "en" else "fact"},
                notes=notes,
            ))
    for suffix, q, facts in XLING:
        items.append(Item(
            id=f"rag-xling-{suffix}-en", pair=f"rag-xling-{suffix}", suite=SUITE, kind="xling",
            lang="en", style="rag", question=q, scorer="rag",
            grading="both",  # English answer over Bangla text: paraphrase is likely
            expect={"answerable": True, "facts": facts, "match": "fact", "fixture": XLING_FIXTURE},
            notes="English question, Bangla context (eval-only fixture).",
        ))
    return items
