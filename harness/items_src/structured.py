"""structured: extract fields from a short synthetic notice into a fixed JSON
schema (10 pairs, English and Bangla). All institutions are fictional.

The schema and instruction are in English for both languages (as an app's
extraction prompt would be); Bangla notices carry Bangla numerals, so the
Bangla side also tests numeral conversion into JSON integers and ISO dates.

Scored programmatically (scorer `json_extract`):
  strict   the whole reply parses as one JSON object
  parsed   a JSON object parses after removing a code fence or surrounding
           text (the first {...} block)
  keys     exactly the schema keys
  values   every value equals the expected one: ints and null exactly, dates
           as YYYY-MM-DD, strings by case-folded containment of any listed form
pass = parsed and keys and values. `strict` is reported separately.
"""

from __future__ import annotations

from t1eval.items import Item, pair_items

SUITE = "structured"
INSTRUCTION = (
    "Extract the following fields from the notice and return only a JSON object with exactly "
    "these keys: {keys}. {types} Use null for any field the notice does not state. "
    "Do not add any other text."
)

# (suffix, keys -> type description, en notice, bn notice, expected values)
# Expected string values are lists of accepted forms (English and Bangla).
PAIRS = [
    ("fee", {"event": "string", "date": "YYYY-MM-DD", "fee_tk": "integer", "venue": "string"},
     "Northfield University: The annual science fair will be held on 14 March 2026 in the Central Auditorium. "
     "The registration fee is Tk 750 per team.",
     "নর্থফিল্ড বিশ্ববিদ্যালয়: বার্ষিক বিজ্ঞান মেলা ১৪ মার্চ ২০২৬ তারিখে কেন্দ্রীয় মিলনায়তনে অনুষ্ঠিত হবে। "
     "প্রতি দলের নিবন্ধন ফি ৭৫০ টাকা।",
     {"event": ["science fair", "বিজ্ঞান মেলা"], "date": "2026-03-14", "fee_tk": 750,
      "venue": ["Central Auditorium", "কেন্দ্রীয় মিলনায়তন"]}),
    ("deadline", {"course_code": "string", "deadline": "YYYY-MM-DD", "late_fee_tk": "integer"},
     "Students of CSE 2105 must submit the project report by 30 April 2026. "
     "A late fee of Tk 200 applies after the deadline.",
     "CSE 2105 কোর্সের শিক্ষার্থীদের ৩০ এপ্রিল ২০২৬-এর মধ্যে প্রকল্প প্রতিবেদন জমা দিতে হবে। "
     "নির্ধারিত সময়ের পরে ২০০ টাকা বিলম্ব ফি প্রযোজ্য।",
     {"course_code": ["CSE 2105", "CSE2105"], "deadline": "2026-04-30", "late_fee_tk": 200}),
    ("seats", {"program": "string", "seats": "integer", "application_start": "YYYY-MM-DD",
               "application_end": "YYYY-MM-DD"},
     "Applications for the MSc in Data Science (40 seats) open on 2 May 2026 and close on 20 May 2026.",
     "ডেটা সায়েন্সে এমএসসি প্রোগ্রামের (৪০টি আসন) আবেদন ২ মে ২০২৬ থেকে শুরু হয়ে ২০ মে ২০২৬-এ শেষ হবে।",
     {"program": ["Data Science", "ডেটা সায়েন্স"], "seats": 40, "application_start": "2026-05-02",
      "application_end": "2026-05-20"}),
    ("closure", {"reason": "string", "closed_from": "YYYY-MM-DD", "closed_to": "YYYY-MM-DD",
                 "exams_rescheduled": "boolean"},
     "The campus will remain closed from 9 April 2026 to 12 April 2026 for Eid. "
     "Exams scheduled in this period will be rescheduled.",
     "ঈদের কারণে ৯ এপ্রিল ২০২৬ থেকে ১২ এপ্রিল ২০২৬ পর্যন্ত ক্যাম্পাস বন্ধ থাকবে। "
     "এই সময়ে নির্ধারিত পরীক্ষাগুলো পুনর্নির্ধারণ করা হবে।",
     {"reason": ["Eid", "ঈদ"], "closed_from": "2026-04-09", "closed_to": "2026-04-12",
      "exams_rescheduled": True}),
    ("scholarship", {"min_cgpa": "number", "waiver_percent": "integer", "semester": "string"},
     "Students with a CGPA of 3.80 or above in Spring 2026 will receive a 75% tuition waiver in Summer 2026.",
     "স্প্রিং ২০২৬-এ সিজিপিএ ৩.৮০ বা তার বেশি পাওয়া শিক্ষার্থীরা সামার ২০২৬-এ টিউশন ফিতে ৭৫% ছাড় পাবে।",
     {"min_cgpa": 3.8, "waiver_percent": 75, "semester": ["Summer 2026", "সামার ২০২৬"]}),
    ("bus", {"route": "string", "departure_time": "HH:MM (24-hour)", "from": "string", "fare_tk": "integer"},
     "Route 5 buses leave Gulshan 1 at 7:40 am for the campus. The monthly fare is not changed.",
     "রুট ৫-এর বাস সকাল ৭:৪০-এ গুলশান ১ থেকে ক্যাম্পাসের উদ্দেশে ছাড়ে। মাসিক ভাড়া অপরিবর্তিত।",
     {"route": ["5", "৫"], "departure_time": "07:40", "from": ["Gulshan 1", "গুলশান ১", "গুলশান 1"],
      "fare_tk": None}),
    ("hostel", {"hall": "string", "rent_tk": "integer", "deadline": "YYYY-MM-DD", "female_only": "boolean"},
     "Seats are available in Shapla Hall, a residence for female students. The monthly rent is Tk 3,200. "
     "Apply by 15 June 2026.",
     "শাপলা হলে আসন খালি আছে; এটি ছাত্রীদের আবাসিক হল। মাসিক ভাড়া ৩,২০০ টাকা। ১৫ জুন ২০২৬-এর মধ্যে আবেদন করতে হবে।",
     {"hall": ["Shapla", "শাপলা"], "rent_tk": 3200, "deadline": "2026-06-15", "female_only": True}),
    ("result", {"exam": "string", "result_date": "YYYY-MM-DD", "portal": "string", "rescrutiny_fee_tk": "integer"},
     "Results of the Fall 2025 final examinations will be published on 25 January 2026 on the student portal. "
     "Re-scrutiny costs Tk 500 per course.",
     "ফল ২০২৫ চূড়ান্ত পরীক্ষার ফলাফল ২৫ জানুয়ারি ২০২৬ তারিখে স্টুডেন্ট পোর্টালে প্রকাশ করা হবে। "
     "পুনর্নিরীক্ষণ ফি প্রতি কোর্স ৫০০ টাকা।",
     {"exam": ["Fall 2025", "ফল ২০২৫"], "result_date": "2026-01-25",
      "portal": ["student portal", "স্টুডেন্ট পোর্টাল"], "rescrutiny_fee_tk": 500}),
    ("lab", {"lab": "string", "rules": "list of strings", "fine_tk": "integer"},
     "Physics Lab rules: wear closed shoes; no food inside. The notice does not set any fine.",
     "পদার্থবিজ্ঞান ল্যাবের নিয়ম: বন্ধ জুতা পরতে হবে; ভেতরে খাবার নিষিদ্ধ। বিজ্ঞপ্তিতে কোনো জরিমানা নির্ধারণ করা হয়নি।",
     {"lab": ["Physics", "পদার্থবিজ্ঞান"], "rules": {"len": 2}, "fine_tk": None}),
    ("convocation", {"convocation": "integer", "date": "YYYY-MM-DD", "gown_fee_tk": "integer",
                     "chief_guest": "string"},
     "The 9th Convocation will be held on 18 December 2026. Graduates must pay a gown fee of Tk 1,500.",
     "৯ম সমাবর্তন ১৮ ডিসেম্বর ২০২৬ তারিখে অনুষ্ঠিত হবে। স্নাতকদের ১,৫০০ টাকা গাউন ফি দিতে হবে।",
     {"convocation": 9, "date": "2026-12-18", "gown_fee_tk": 1500, "chief_guest": None}),
]


def _instruction(schema: dict[str, str]) -> str:
    keys = ", ".join(f'"{k}"' for k in schema)
    types = "Types: " + "; ".join(f"{k}: {t}" for k, t in schema.items()) + "."
    return INSTRUCTION.format(keys=keys, types=types)


def build() -> list[Item]:
    items: list[Item] = []
    for suffix, schema, en, bn, values in PAIRS:
        instruction = _instruction(schema)
        expect = {"keys": list(schema), "values": values}
        items += pair_items(
            pair=f"js-{suffix}",
            suite=SUITE,
            kind="extract",
            style="plain",
            scorer="json_extract",
            en={"q": f"{instruction}\n\nNotice:\n{en}", "expect": expect},
            bn={"q": f"{instruction}\n\nNotice:\n{bn}", "expect": expect},
        )
    return items
