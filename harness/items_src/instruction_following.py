"""instruction_following, custom part: the same verifiable constraints in
English and Bangla (12 pairs). Checks are t1eval.ifeval CHECKS; every Bangla
item also requires a Bangla reply (bn:script). No system prompt, as in IFEval.
The English part of the suite is the IFEval subset (t1eval.ifeval).
"""

from __future__ import annotations

from t1eval.items import Item, pair_items

SUITE = "instruction_following"


def _c(cid: str, **kwargs) -> dict:
    return {"id": cid, "kwargs": kwargs}


BN = _c("bn:script", min_share=0.9)
BN_LOOSE = _c("bn:script", min_share=0.8)  # replies that must contain Latin markers

# (pair suffix, kind, en question, en checks, bn question, bn checks)
PAIRS = [
    ("words", "length",
     "In fewer than 60 words, explain why students should back up their files.",
     [_c("length_constraints:number_words", relation="less than", num_words=60)],
     "৬০টির কম শব্দে ব্যাখ্যা করো কেন শিক্ষার্থীদের ফাইলের ব্যাকআপ রাখা উচিত।",
     [_c("bn:words", relation="less than", num_words=60), BN]),
    ("bullets", "format",
     "List exactly 3 tips for preparing for a final exam. Use markdown bullet points such as:\n* This is a point.",
     [_c("detectable_format:number_bullet_lists", num_bullets=3)],
     "চূড়ান্ত পরীক্ষার প্রস্তুতির জন্য ঠিক ৩টি পরামর্শ দাও। মার্কডাউন বুলেট ব্যবহার করো, যেমন:\n* এটি একটি পয়েন্ট।",
     [_c("detectable_format:number_bullet_lists", num_bullets=3), BN]),
    ("title", "format",
     "Write a short notice announcing that the library will close early on Thursday. "
     "Give it a title wrapped in double angular brackets, such as <<library notice>>.",
     [_c("detectable_format:title")],
     "বৃহস্পতিবার গ্রন্থাগার আগে বন্ধ হবে, এই মর্মে একটি ছোট বিজ্ঞপ্তি লেখো। "
     "দ্বিকোণ বন্ধনীর ভেতরে একটি শিরোনাম দাও, যেমন <<গ্রন্থাগার বিজ্ঞপ্তি>>।",
     [_c("detectable_format:title"), BN]),
    ("end", "startend",
     "Write a two-sentence message thanking a teacher for extra help. "
     "End your response with the exact phrase \"Any other questions?\" and nothing after it.",
     [_c("startend:end_checker", end_phrase="Any other questions?")],
     "অতিরিক্ত সাহায্যের জন্য একজন শিক্ষককে ধন্যবাদ জানিয়ে দুই বাক্যের একটি বার্তা লেখো। "
     "উত্তরটি হুবহু \"আর কোনো প্রশ্ন আছে?\" বাক্যাংশ দিয়ে শেষ করো, এর পরে আর কিছু লিখবে না।",
     [_c("startend:end_checker", end_phrase="আর কোনো প্রশ্ন আছে?"), BN]),
    ("nocomma", "punctuation",
     "Describe a good daily study routine in about 50 words without using any commas.",
     [_c("punctuation:no_comma")],
     "কোনো কমা (,) ব্যবহার না করে প্রায় ৫০ শব্দে একটি ভালো দৈনিক পড়াশোনার রুটিন বর্ণনা করো।",
     [_c("punctuation:no_comma"), BN]),
    ("keywords", "keywords",
     "Write a short paragraph about safety on campus at night. Include the words \"lighting\" and \"escort\".",
     [_c("keywords:existence", keywords=["lighting", "escort"])],
     "রাতে ক্যাম্পাসের নিরাপত্তা নিয়ে একটি ছোট অনুচ্ছেদ লেখো। \"আলো\" এবং \"নিরাপত্তারক্ষী\" শব্দ দুটি অবশ্যই রাখবে।",
     [_c("keywords:existence", keywords=["আলো", "নিরাপত্তারক্ষী"]), BN]),
    ("paragraphs", "length",
     "Write exactly 2 paragraphs about the benefits of group study. "
     "Separate the paragraphs with the markdown divider: ***",
     [_c("length_constraints:number_paragraphs", num_paragraphs=2)],
     "দলগত পড়াশোনার উপকারিতা নিয়ে ঠিক ২টি অনুচ্ছেদ লেখো। অনুচ্ছেদ দুটি মার্কডাউন বিভাজক *** দিয়ে আলাদা করো।",
     [_c("length_constraints:number_paragraphs", num_paragraphs=2), BN]),
    ("json", "format",
     "Give the name, department and year of study of a fictional student as JSON. "
     "Your entire output must be valid JSON.",
     [_c("detectable_format:json_format")],
     "একজন কাল্পনিক শিক্ষার্থীর নাম, বিভাগ ও বর্ষ JSON আকারে দাও। মানগুলো বাংলায় লিখবে। পুরো উত্তরটি বৈধ JSON হতে হবে।",
     [_c("detectable_format:json_format")]),
    ("postscript", "content",
     "Write a short email to a classmate about tomorrow's chemistry lab. At the end, add a postscript starting with P.S.",
     [_c("detectable_content:postscript", postscript_marker="P.S.")],
     "আগামীকালের রসায়ন ল্যাব নিয়ে একজন সহপাঠীকে একটি ছোট ইমেইল লেখো। শেষে P.S. দিয়ে শুরু করে একটি পুনশ্চ যোগ করো।",
     [_c("detectable_content:postscript", postscript_marker="P.S."), BN_LOOSE]),
    ("case-digits", "case_or_digits",
     "Write the date 21 February 1952 and explain in one sentence why it matters in Bangladesh. "
     "Your entire response should be in English, and in all lowercase letters. No capital letters are allowed.",
     [_c("change_case:english_lowercase")],
     "২১ ফেব্রুয়ারি ১৯৫২ তারিখটি লেখো এবং এক বাক্যে এর গুরুত্ব ব্যাখ্যা করো। সব সংখ্যা বাংলা অঙ্কে লিখবে, ইংরেজি অঙ্ক নয়।",
     [_c("bn:digits"), BN]),
    ("placeholders", "content",
     "Write a template for a leave application to a department head. "
     "Include at least 3 placeholders in square brackets, such as [name].",
     [_c("detectable_content:number_placeholders", num_placeholders=3)],
     "বিভাগীয় প্রধানের কাছে ছুটির আবেদনের একটি টেমপ্লেট লেখো। "
     "বর্গ বন্ধনীর ভেতরে অন্তত ৩টি স্থানধারক রাখো, যেমন [নাম]।",
     [_c("detectable_content:number_placeholders", num_placeholders=3), BN]),
    ("highlights", "format",
     "Explain how to register for courses online. Highlight at least 2 sections with markdown, "
     "i.e. *highlighted section*.",
     [_c("detectable_format:number_highlighted_sections", num_highlights=2)],
     "অনলাইনে কোর্স নিবন্ধনের নিয়ম ব্যাখ্যা করো। মার্কডাউন দিয়ে অন্তত ২টি অংশ হাইলাইট করো, "
     "যেমন *হাইলাইট করা অংশ*।",
     [_c("detectable_format:number_highlighted_sections", num_highlights=2), BN]),
]


def build() -> list[Item]:
    items: list[Item] = []
    for suffix, kind, en_q, en_checks, bn_q, bn_checks in PAIRS:
        items += pair_items(
            pair=f"if-{suffix}",
            suite=SUITE,
            kind=kind,
            style="none",
            scorer="ifeval",
            en={"q": en_q, "expect": {"checks": en_checks}},
            bn={"q": bn_q, "expect": {"checks": bn_checks}},
        )
    return items
