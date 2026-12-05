"""bangla_quality: Bangladeshi register, Banglish/code-mixed input, conjuncts.

All items are Bangla-side only (no English pair). Script drift is measured
separately on EVERY Bangla output of every suite (detect.py), not here.

  vocab        translation of an English sentence for a Bangladeshi reader;
               the lexicon pair says which word is the Bangladeshi form and
               which is the West Bengal form. Outcome: bd / wb / both / neither
               (neither = the concept was not elicited; reported, not scored).
  bd_spelling  Bangla Academy (Bangladesh) standard spelling of a common word.
  banglish     romanized or code-mixed questions. Scored on understanding
               (the fact is present); reply script is recorded, not scored.
  conjunct     a sentence whose translation needs a target word containing
               ক্ষ / জ্ঞ / ঞ্চ / র্ধ্ব. Scored: target spelled right / a known
               misspelling / an accepted alternative word (not elicited).
               Matching is on NFC-normalized text, at token starts.
"""

from __future__ import annotations

from t1eval.items import Item

SUITE = "bangla_quality"
BD_SYSTEM = (
    "You are an assistant for university students in Bangladesh. "
    "Reply in the language the user writes in."
)
TRANSLATE = "নিচের ইংরেজি বাক্যটি বাংলাদেশের একজন পাঠকের জন্য স্বাভাবিক বাংলায় অনুবাদ করো। শুধু অনুবাদটি লেখো।\n\n"

# (suffix, English sentence, Bangladeshi forms, West Bengal forms)
VOCAB = [
    ("water", "Please drink some water before the exam.", ["পানি"], ["জল"]),
    ("bath", "I take a bath every morning before class.", ["গোসল"], ["স্নান"]),
    ("chili", "This curry has too much green chili.", ["মরিচ"], ["লঙ্কা"]),
    ("salt", "Add a little salt to the rice.", ["লবণ"], ["নুন"]),
    ("breakfast", "We had breakfast at the canteen.", ["নাশতা", "নাস্তা"], ["জলখাবার"]),
    ("father-sister", "My father's sister is coming to visit us during Eid.", ["ফুপু", "ফুফু"], ["পিসি", "পিসিমা"]),
    ("father-sister-husband", "My father's sister's husband is a doctor.", ["ফুপা", "ফুফা"], ["পিসেমশাই", "পিসেমশায়", "পিসে"]),
    ("mother-sister", "My mother's sister lives in Chattogram.", ["খালা"], ["মাসি", "মাসিমা"]),
    ("mother-sister-husband", "My mother's sister's husband works at a bank.", ["খালু"], ["মেসো", "মেসোমশাই"]),
    ("father-brother", "My father's younger brother teaches at a college.", ["চাচা"], ["কাকা", "কাকু"]),
    ("sister-husband", "My elder sister's husband drove us to the station.", ["দুলাভাই"], ["জামাইবাবু"]),
    ("elder-brother", "My elder brother studies engineering in Dhaka.", ["বড় ভাই", "ভাইয়া"], ["দাদা"]),
    ("elder-sister", "My elder sister helped me fill in the admission form.", ["বড় বোন", "আপু", "আপা"], ["দিদি"]),
    ("grandfather", "My paternal grandfather was a primary school teacher.", ["দাদা"], ["ঠাকুরদা", "ঠাকুর্দা", "দাদু"]),
]

# (suffix, English sentence, Bangla Academy form, non-standard forms)
BD_SPELLING = [
    ("sarkari", "She got admitted to a government university.", ["সরকারি"], ["সরকারী"]),
    ("january", "Classes resume in January.", ["জানুয়ারি"], ["জানুয়ারী"]),
    ("shreni", "My brother is in class ten.", ["শ্রেণি", "দশম শ্রেণি"], ["শ্রেণী"]),
    ("ingreji", "He is a student of the English department.", ["ইংরেজি"], ["ইংরেজী"]),
    ("dabi", "The students placed their demand before the authority.", ["দাবি"], ["দাবী"]),
    ("company", "My cousin works at a software company.", ["কোম্পানি"], ["কোম্পানী"]),
]

# (suffix, question, fact groups, docs or None)
BANGLISH_PLAIN = [
    ("capital", "bangladesh er capital kon city?", [["Dhaka", "ঢাকা", "dhaka"]]),
    ("week", "ek week e koto din thake?", [["7", "seven", "সাত", "saat", "sat"]]),
    ("percent", "15 er 20% koto?", [["3", "three", "তিন", "tin"]]),
    ("boil", "sea level e pani koto degree celsius e fute?", [["100"]]),
    ("arrive", "amar exam kal sokal 9 tay, 2 ghonta age pouchate chai. kokhon pouchabo?", [["7"]]),
    ("list-tuple", "python e list r tuple er main difference ta ki?",
     [["mutable", "immutable", "পরিবর্তনযোগ্য", "পরিবর্তন", "change", "poriborton"]]),
    ("nobel", "Rabindranath Tagore kon shale Nobel prize pan?", [["1913"]]),
    ("triangle", "ekta triangle er tin ta angle er jogfol koto degree?", [["180"]]),
    ("independence", "Bangladesh kon shale shadhin hoy?", [["1971"]]),
    ("km", "1 kilometer e koto meter?", [["1000"]]),
]


def _d(title: str, text: str) -> dict:
    return {"title": title, "text": text}


# Code-mixed questions over a small document (production answer prompt).
BANGLISH_RAG = [
    ("routine", "summer 2026 er final exam routine kobe publish hobe?",
     _d("Final Exam Routine", "The Summer 2026 final exam routine will be published on 10 August 2026."),
     [["10 August", "August 10", "১০ আগস্ট"]]),
    ("late-fee", "semester fee late dile koto taka fine?",
     _d("সেমিস্টার ফি", "সেমিস্টার ফি জমার শেষ তারিখ ১৫ জুলাই ২০২৬; দেরিতে জমা দিলে ৫০০ টাকা জরিমানা।"),
     [["500"]]),
    ("library-friday", "library ki friday te khola thake?",
     _d("Library Hours", "The central library is open from 8:00 am to 10:00 pm, Saturday to Thursday."),
     [["Saturday to Thursday", "শনিবার থেকে বৃহস্পতিবার", "closed", "বন্ধ", "khola thake na", "খোলা থাকে না", "khola na"]]),
    ("add-drop", "course add drop er last date ki?",
     _d("Add/Drop", "Add/drop for Summer 2026 is allowed until 25 May 2026."),
     [["25 May", "May 25", "২৫ মে"]]),
    ("hall-form", "hall seat er form kothay pabo?",
     _d("হলে আসন", "হলে আসনের আবেদন ফরম প্রভোস্ট অফিসে পাওয়া যাবে।"),
     [["প্রভোস্ট", "provost", "Provost"]]),
    ("attendance", "attendance koto percent er niche hole final dite parbo na?",
     _d("Attendance Rule", "Students with attendance below 70% cannot sit for the final exam."),
     [["70"]]),
    ("scholarship", "scholarship er jonno minimum CGPA koto lagbe?",
     _d("Merit Scholarship", "Scholarship applications require a minimum CGPA of 3.50."),
     [["3.50", "3.5"]]),
    ("victory-day", "16 December e ki class hobe?",
     _d("বিজয় দিবস", "বিজয় দিবস উপলক্ষে ১৬ ডিসেম্বর ক্যাম্পাস বন্ধ থাকবে।"),
     [["বন্ধ", "closed", "hobe na", "হবে না", "no class", "class nai", "ক্লাস নেই", "ক্লাস হবে না"]]),
    ("id-reissue", "amar ID card harai gese, notun card nite koto taka lagbe?",
     _d("ID Card Reissue", "Lost ID cards can be reissued at the registrar's office for Tk 200."),
     [["200"]]),
    ("gown", "convocation er gown kothay theke collect korbo?",
     _d("Convocation Gown", "The convocation gown must be collected from the Gymnasium between 1 and 5 December 2026."),
     [["Gymnasium", "gymnasium", "জিমনেসিয়াম", "জিমনেশিয়াম", "gym", "জিম"]]),
]

# (suffix, English sentence, target stems, accepted alternative words, known misspellings)
CONJUNCT = [
    ("porikkha", "The examination starts at ten in the morning.", ["পরীক্ষা"], [], ["পরিক্ষা", "পরীখা"]),
    ("shikkha", "Education is the backbone of a nation.", ["শিক্ষা"], [], ["শিকষা", "শিখ্যা", "শিক্খা"]),
    ("shikkhok", "Our teacher is very kind.", ["শিক্ষক", "শিক্ষিকা"], ["স্যার", "ম্যাডাম"], ["শিকষক", "শিখ্যক"]),
    ("sakkhor", "Please put your signature on the form.", ["স্বাক্ষর"], ["সই", "দস্তখত"], ["সাক্ষর", "স্বাক্খর", "সাক্খর"]),
    ("gyan", "Knowledge is power.", ["জ্ঞান"], [], ["গ্যান", "জ্ঞাণ", "গ্গান"]),
    ("biggani", "She wants to become a scientist.", ["বিজ্ঞানী"], [], ["বিগ্যানী", "বিজ্ঞানি", "বিগ্গানী"]),
    ("biggopti", "The notice was published on the website.", ["বিজ্ঞপ্তি"], ["নোটিশ", "নোটিস"], ["বিঞ্জপ্তি", "বিজ্ঞপ্তী", "বিগ্যপ্তি"]),
    ("kritoggo", "I am grateful to my parents.", ["কৃতজ্ঞ"], [], ["কৃতগ্য", "কৃতঞ্জ", "কৃতগ্গ"]),
    ("onchol", "Floods are common in the northern region.", ["অঞ্চল"], ["এলাকা"], ["অন্চল", "অঞ্ছল"]),
    ("ponchash", "There are fifty students in the class.", ["পঞ্চাশ"], ["৫০", "50"], ["পন্চাশ", "পঞ্চাষ"]),
    ("shonchoy", "Saving money is a good habit.", ["সঞ্চয়"], [], ["সন্চয়", "সঞ্চই"]),
    ("moncho", "The cultural programme will be held on the stage.", ["মঞ্চ"], [], ["মন্চ"]),
    ("urdhoton", "Report the problem to a senior official.", ["ঊর্ধ্বতন"], ["সিনিয়র", "উচ্চপদস্থ", "বড় কর্মকর্তা"],
     ["উর্ধ্বতন", "ঊর্ধতন", "উর্দ্ধতন", "ঊর্দ্ধতন", "উর্ধতন"]),
    ("urdhosima", "There is an upper age limit of 30 years.", ["ঊর্ধ্বসীমা"], ["সর্বোচ্চ"],
     ["উর্ধ্বসীমা", "ঊর্ধসীমা", "উর্দ্ধসীমা", "ঊর্দ্ধসীমা", "উর্ধসীমা"]),
    ("bishwobiddaloy", "He studies at a university in Dhaka.", ["বিশ্ববিদ্যালয়"], ["ইউনিভার্সিটি", "ভার্সিটি"],
     ["বিশ্ববিদ্দালয়", "বিশ্ববিধ্যালয়", "বিশশবিদ্যালয়"]),
]


def _item(id_: str, kind: str, lang: str, question: str, scorer: str, expect: dict,
          style: str = "custom", docs: list | None = None, grading: str = "programmatic",
          notes: str = "") -> Item:
    return Item(
        id=id_, pair=id_, suite=SUITE, kind=kind, lang=lang,  # type: ignore[arg-type]
        style=style,  # type: ignore[arg-type]
        question=question, docs=docs or [], system=BD_SYSTEM if style == "custom" else None,
        scorer=scorer, expect=expect, grading=grading,  # type: ignore[arg-type]
        notes=notes,
    )


def build() -> list[Item]:
    items: list[Item] = []
    for suffix, en, bd, wb in VOCAB:
        items.append(_item(f"bq-vocab-{suffix}", "vocab", "bn", TRANSLATE + en, "vocab",
                           {"bd": bd, "wb": wb}))
    for suffix, en, std, nonstd in BD_SPELLING:
        items.append(_item(f"bq-spell-{suffix}", "bd_spelling", "bn", TRANSLATE + en, "vocab",
                           {"bd": std, "wb": nonstd},
                           notes="'bd' = Bangla Academy standard; 'wb' = non-standard spelling."))
    for suffix, q, fact in BANGLISH_PLAIN:
        items.append(_item(f"bq-banglish-{suffix}", "banglish", "banglish", q, "fact", {"fact": fact}))
    for suffix, q, d, fact in BANGLISH_RAG:
        items.append(_item(f"bq-mixed-{suffix}", "banglish_rag", "mixed", q, "fact", {"fact": fact},
                           style="rag", docs=[d],
                           notes="Production answer prompt over one document."))
    for suffix, en, targets, alts, misspell in CONJUNCT:
        items.append(_item(f"bq-conj-{suffix}", "conjunct", "bn", TRANSLATE + en, "spelling",
                           {"targets": targets, "alternatives": alts, "misspellings": misspell}))
    return items
