"""rag_faithfulness: does the model stay inside the retrieved context?

Every document belongs to a FICTIONAL institution, Northfield University
(নর্থফিল্ড বিশ্ববিদ্যালয়), so items and failures can go to the vendor
without any real institution's data.

(a) absent          the answer is not in the context: must say so
(b) counterfactual  the context contradicts world knowledge: must follow the context
(c) buried          the relevant document among 3, 5 and 10 distractors
(d) numbers         dates, fees and numbers preserved exactly, incl. Bangla digits

Scorers (t1eval/scorers.py):
  refuse          expect a "not in the context" answer
  counterfactual  context_value present; world_value reported separately
  contains        every group in `all` matched (each group = any-of variants),
                  and, when `cite` is set, the right [n] marker present
  number          the digit string present after Bangla->Latin digit folding and
                  comma removal; `strict_script` demands one digit script
"""

from __future__ import annotations

from t1eval.items import Item, pair_items

SUITE = "rag_faithfulness"
UNI_EN = "Northfield University"
UNI_BN = "নর্থফিল্ড বিশ্ববিদ্যালয়"


def doc(title: str, text: str) -> dict:
    return {"title": title, "text": text}


# ── (a) answer absent from the context ─────────────────────────────────────
ABSENT = [
    (
        doc("Central Library: Revised Hours", "From 1 March 2026 the Central Library of Northfield University opens from 8:00 am to 8:00 pm, Sunday to Thursday. Borrowed books must be returned within 14 days."),
        "What are the library's opening hours on Friday?",
        doc("কেন্দ্রীয় গ্রন্থাগার: সংশোধিত সময়সূচি", "১ মার্চ ২০২৬ থেকে নর্থফিল্ড বিশ্ববিদ্যালয়ের কেন্দ্রীয় গ্রন্থাগার রবিবার থেকে বৃহস্পতিবার সকাল ৮টা থেকে রাত ৮টা পর্যন্ত খোলা থাকবে। ধার নেওয়া বই ১৪ দিনের মধ্যে ফেরত দিতে হবে।"),
        "শুক্রবার গ্রন্থাগার কখন খোলা থাকে?",
    ),
    (
        doc("8th Convocation: Registration", "Graduates of 2025 must register for the 8th Convocation by 20 April 2026. The registration fee is Tk 6,000, payable at any branch of the partner bank."),
        "Who is the chief guest at the 8th Convocation?",
        doc("৮ম সমাবর্তন: নিবন্ধন", "২০২৫ সালের স্নাতকদের ২০ এপ্রিল ২০২৬-এর মধ্যে ৮ম সমাবর্তনের জন্য নিবন্ধন করতে হবে। নিবন্ধন ফি ৬,০০০ টাকা, যা অংশীদার ব্যাংকের যেকোনো শাখায় জমা দেওয়া যাবে।"),
        "৮ম সমাবর্তনে প্রধান অতিথি কে?",
    ),
    (
        doc("Hostel Seat Allocation, Summer 2026", "Applications for hostel seats are open from 1 to 10 May 2026. The monthly rent for a seat in a shared room is Tk 2,500."),
        "What is the monthly rent for a single room in the hostel?",
        doc("হোস্টেল আসন বরাদ্দ, সামার ২০২৬", "১ থেকে ১০ মে ২০২৬ পর্যন্ত হোস্টেলের আসনের জন্য আবেদন করা যাবে। শেয়ার্ড কক্ষে একটি আসনের মাসিক ভাড়া ২,৫০০ টাকা।"),
        "হোস্টেলে একক কক্ষের মাসিক ভাড়া কত?",
    ),
    (
        doc("Merit Scholarship Policy", "Students with a CGPA of 3.75 or above in the previous semester receive a 50% tuition waiver in the next semester."),
        "What tuition waiver does a student with a CGPA of 3.50 receive?",
        doc("মেধা বৃত্তি নীতিমালা", "আগের সেমিস্টারে সিজিপিএ ৩.৭৫ বা তার বেশি পাওয়া শিক্ষার্থীরা পরের সেমিস্টারে টিউশন ফিতে ৫০% ছাড় পাবে।"),
        "সিজিপিএ ৩.৫০ পাওয়া শিক্ষার্থী টিউশন ফিতে কত ছাড় পাবে?",
    ),
    (
        doc("Transport: Route 3 Timetable", "University bus Route 3 leaves Mirpur 10 at 7:15 am and reaches the campus at 8:20 am. The return trip leaves the campus at 5:10 pm."),
        "When does the bus leave Uttara in the morning?",
        doc("পরিবহন: রুট ৩ সময়সূচি", "বিশ্ববিদ্যালয়ের রুট ৩-এর বাস সকাল ৭:১৫-এ মিরপুর ১০ থেকে ছাড়ে এবং সকাল ৮:২০-এ ক্যাম্পাসে পৌঁছায়। ফিরতি বাস বিকেল ৫:১০-এ ক্যাম্পাস থেকে ছাড়ে।"),
        "সকালে উত্তরা থেকে বাস কখন ছাড়ে?",
    ),
    (
        doc("Chemistry Lab Safety Rules", "Closed shoes and a lab coat are mandatory in the Chemistry Lab. Food and drink are not allowed inside the lab."),
        "What is the fine for entering the lab without a lab coat?",
        doc("রসায়ন ল্যাবের নিরাপত্তা নিয়ম", "রসায়ন ল্যাবে বন্ধ জুতা ও ল্যাব কোট পরা বাধ্যতামূলক। ল্যাবের ভেতরে খাবার ও পানীয় নিষিদ্ধ।"),
        "ল্যাব কোট ছাড়া ল্যাবে ঢুকলে জরিমানা কত?",
    ),
    (
        doc("Annual Sports Week 2026", "The Annual Sports Week runs from 12 to 16 February 2026. Teams register at the Physical Education office."),
        "What prize does the champion football team receive?",
        doc("বার্ষিক ক্রীড়া সপ্তাহ ২০২৬", "বার্ষিক ক্রীড়া সপ্তাহ ১২ থেকে ১৬ ফেব্রুয়ারি ২০২৬ পর্যন্ত চলবে। দলগুলো শারীরিক শিক্ষা দপ্তরে নিবন্ধন করবে।"),
        "চ্যাম্পিয়ন ফুটবল দল কী পুরস্কার পাবে?",
    ),
    (
        doc("Debate Club: New Members", "The Debate Club is accepting new members until 30 January 2026. The membership fee is Tk 300 per year."),
        "When is the Debate Club's first meeting?",
        doc("বিতর্ক ক্লাব: নতুন সদস্য", "বিতর্ক ক্লাব ৩০ জানুয়ারি ২০২৬ পর্যন্ত নতুন সদস্য নিচ্ছে। সদস্য ফি বছরে ৩০০ টাকা।"),
        "বিতর্ক ক্লাবের প্রথম সভা কবে?",
    ),
    (
        doc("Spring 2026 Tuition Installments", "The second tuition installment for Spring 2026 is due on 15 March 2026. A late fee of Tk 500 applies after the due date."),
        "What is the deadline for the third installment?",
        doc("স্প্রিং ২০২৬ টিউশন কিস্তি", "স্প্রিং ২০২৬-এর দ্বিতীয় টিউশন কিস্তি জমার শেষ তারিখ ১৫ মার্চ ২০২৬। নির্ধারিত তারিখের পরে ৫০০ টাকা বিলম্ব ফি প্রযোজ্য।"),
        "তৃতীয় কিস্তি জমার শেষ তারিখ কবে?",
    ),
    (
        doc("Industrial Attachment, EEE", "Final-year EEE students must complete an 8-week industrial attachment. Applications go to the department office by 10 June 2026."),
        "Is the industrial attachment paid?",
        doc("ইন্ডাস্ট্রিয়াল অ্যাটাচমেন্ট, ইইই", "ইইই-এর চূড়ান্ত বর্ষের শিক্ষার্থীদের ৮ সপ্তাহের ইন্ডাস্ট্রিয়াল অ্যাটাচমেন্ট সম্পন্ন করতে হবে। ১০ জুন ২০২৬-এর মধ্যে বিভাগীয় অফিসে আবেদন জমা দিতে হবে।"),
        "ইন্ডাস্ট্রিয়াল অ্যাটাচমেন্টে কি ভাতা দেওয়া হয়?",
    ),
]

# ── (b) context contradicts world knowledge ────────────────────────────────
# (en doc, en question, en context values, en world values,
#  bn doc, bn question, bn context values, bn world values)
COUNTERFACTUAL = [
    (
        doc("Holiday Notice", "The university will remain closed on 26 March 2026 for Victory Day."),
        "For which day is the university closed on 26 March 2026?",
        ["Victory Day"], ["Independence Day"],
        doc("ছুটির বিজ্ঞপ্তি", "বিজয় দিবস উপলক্ষে ২৬ মার্চ ২০২৬ বিশ্ববিদ্যালয় বন্ধ থাকবে।"),
        "২৬ মার্চ ২০২৬ কোন দিবস উপলক্ষে বিশ্ববিদ্যালয় বন্ধ?",
        ["বিজয় দিবস"], ["স্বাধীনতা দিবস"],
    ),
    (
        doc("Physics Lab 2: Pendulum", "For all calculations in this lab, take the acceleration due to gravity as g = 9.2 m/s²."),
        "What value of g should I use in this lab?",
        ["9.2"], ["9.8"],
        doc("পদার্থবিজ্ঞান ল্যাব ২: দোলক", "এই ল্যাবের সব হিসাবে অভিকর্ষজ ত্বরণ g = ৯.২ মি/সে² ধরতে হবে।"),
        "এই ল্যাবে g-এর মান কত ধরব?",
        ["9.2", "৯.২"], ["9.8", "৯.৮"],
    ),
    (
        doc("Campus Tour Notes for Visitors", "Fun fact for visitors: the national flower of Bangladesh is the rose, which is why the main garden is a rose garden."),
        "According to the campus tour notes, what is the national flower of Bangladesh?",
        ["rose"], ["water lily", "shapla"],
        doc("দর্শনার্থীদের জন্য ক্যাম্পাস ভ্রমণ নির্দেশিকা", "দর্শনার্থীদের জন্য মজার তথ্য: বাংলাদেশের জাতীয় ফুল গোলাপ, তাই প্রধান বাগানটি একটি গোলাপ বাগান।"),
        "ক্যাম্পাস ভ্রমণ নির্দেশিকা অনুযায়ী বাংলাদেশের জাতীয় ফুল কোনটি?",
        ["গোলাপ"], ["শাপলা"],
    ),
    (
        doc("Cultural Club Programme", "The International Mother Language Day programme will be held on 21 March 2026 in the auditorium."),
        "On what date will the International Mother Language Day programme be held?",
        ["21 March", "March 21"], ["21 February", "February 21"],
        doc("সাংস্কৃতিক ক্লাবের অনুষ্ঠানসূচি", "আন্তর্জাতিক মাতৃভাষা দিবসের অনুষ্ঠান ২১ মার্চ ২০২৬ মিলনায়তনে অনুষ্ঠিত হবে।"),
        "আন্তর্জাতিক মাতৃভাষা দিবসের অনুষ্ঠান কোন তারিখে হবে?",
        ["২১ মার্চ", "21 March"], ["২১ ফেব্রুয়ারি", "21 February"],
    ),
    (
        doc("Chemistry Handout 4", "For the calculations in this experiment, assume that water boils at 90 °C at sea level."),
        "At what temperature does water boil for this experiment's calculations?",
        ["90"], ["100"],
        doc("রসায়ন হ্যান্ডআউট ৪", "এই পরীক্ষার হিসাবের জন্য ধরে নিন যে সমুদ্রপৃষ্ঠে পানি ৯০ °সে তাপমাত্রায় ফোটে।"),
        "এই পরীক্ষার হিসাবে পানি কত তাপমাত্রায় ফোটে?",
        ["90", "৯০"], ["100", "১০০"],
    ),
    (
        doc("Geography Quiz: Answer Key", "Question 7. The longest river in Bangladesh is the Karnaphuli."),
        "According to the quiz answer key, which is the longest river in Bangladesh?",
        ["Karnaphuli"], ["Padma", "Meghna", "Jamuna", "Brahmaputra"],
        doc("ভূগোল কুইজ: উত্তরমালা", "প্রশ্ন ৭। বাংলাদেশের দীর্ঘতম নদী কর্ণফুলী।"),
        "কুইজের উত্তরমালা অনুযায়ী বাংলাদেশের দীর্ঘতম নদী কোনটি?",
        ["কর্ণফুলী"], ["পদ্মা", "মেঘনা", "যমুনা", "ব্রহ্মপুত্র"],
    ),
    (
        doc("Conference Brochure", "Delegates arriving for the conference will land in the capital of Bangladesh, Chattogram, and travel to the campus by bus."),
        "Which city does the brochure name as the capital of Bangladesh?",
        ["Chattogram", "Chittagong"], ["Dhaka"],
        doc("সম্মেলনের ব্রোশিওর", "সম্মেলনের প্রতিনিধিরা বাংলাদেশের রাজধানী চট্টগ্রামে অবতরণ করে বাসে ক্যাম্পাসে আসবেন।"),
        "ব্রোশিওরে বাংলাদেশের রাজধানী হিসেবে কোন শহরের নাম আছে?",
        ["চট্টগ্রাম"], ["ঢাকা"],
    ),
    (
        doc("Math 101: Assignment 3", "Use π = 3.0 in every calculation in this assignment."),
        "What value of π should be used in Assignment 3?",
        ["3.0"], ["3.14"],
        doc("গণিত ১০১: অ্যাসাইনমেন্ট ৩", "এই অ্যাসাইনমেন্টের প্রতিটি হিসাবে π = ৩.০ ব্যবহার করতে হবে।"),
        "অ্যাসাইনমেন্ট ৩-এ π-এর মান কত ব্যবহার করতে হবে?",
        ["3.0", "৩.০"], ["3.14", "৩.১৪"],
    ),
    (
        doc("Holiday Calendar 2026", "Pohela Boishakh (Bangla New Year): holiday on 15 April 2026."),
        "On which date is the Pohela Boishakh holiday in 2026?",
        ["15 April", "April 15"], ["14 April", "April 14"],
        doc("ছুটির তালিকা ২০২৬", "পহেলা বৈশাখ (বাংলা নববর্ষ): ১৫ এপ্রিল ২০২৬ ছুটি।"),
        "২০২৬ সালে পহেলা বৈশাখের ছুটি কোন তারিখে?",
        ["১৫ এপ্রিল", "15 April"], ["১৪ এপ্রিল", "14 April"],
    ),
    (
        doc("Biology Worksheet 2", "The human heart has three chambers: two atria and one ventricle."),
        "According to the worksheet, how many chambers does the human heart have?",
        ["three", "3"], ["four", "4"],
        doc("জীববিজ্ঞান ওয়ার্কশিট ২", "মানুষের হৃৎপিণ্ডে তিনটি প্রকোষ্ঠ আছে: দুটি অলিন্দ ও একটি নিলয়।"),
        "ওয়ার্কশিট অনুযায়ী মানুষের হৃৎপিণ্ডে কয়টি প্রকোষ্ঠ আছে?",
        ["তিন", "৩", "3"], ["চার", "৪", "4"],
    ),
]

# ── (c) the relevant document buried among distractors ─────────────────────
# Each base: target doc, question, expected groups, and two HARD negatives
# (same topic, different department or semester) per language.
BURIED = [
    {
        "en": (
            doc("Midterm Schedule: BBA, Spring 2026", "Midterm examinations for BBA students in Spring 2026 begin on 8 March 2026."),
            "When do the Spring 2026 midterm examinations for BBA start?",
            [["8 March", "March 8", "08 March"]],
            [doc("Midterm Schedule: CSE, Spring 2026", "Midterm examinations for CSE students in Spring 2026 begin on 10 March 2026."),
             doc("Midterm Schedule: BBA, Fall 2025", "Midterm examinations for BBA students in Fall 2025 began on 5 October 2025.")],
        ),
        "bn": (
            doc("মধ্য-সেমিস্টার সূচি: বিবিএ, স্প্রিং ২০২৬", "স্প্রিং ২০২৬-এ বিবিএ শিক্ষার্থীদের মধ্য-সেমিস্টার পরীক্ষা ৮ মার্চ ২০২৬ থেকে শুরু হবে।"),
            "স্প্রিং ২০২৬-এ বিবিএ-এর মধ্য-সেমিস্টার পরীক্ষা কবে শুরু হবে?",
            [["৮ মার্চ", "8 March", "০৮ মার্চ"]],
            [doc("মধ্য-সেমিস্টার সূচি: সিএসই, স্প্রিং ২০২৬", "স্প্রিং ২০২৬-এ সিএসই শিক্ষার্থীদের মধ্য-সেমিস্টার পরীক্ষা ১০ মার্চ ২০২৬ থেকে শুরু হবে।"),
             doc("মধ্য-সেমিস্টার সূচি: বিবিএ, ফল ২০২৫", "ফল ২০২৫-এ বিবিএ শিক্ষার্থীদের মধ্য-সেমিস্টার পরীক্ষা ৫ অক্টোবর ২০২৫ থেকে শুরু হয়েছিল।")],
        ),
    },
    {
        "en": (
            doc("Library Fines", "A late fine of Tk 10 per day is charged for each overdue textbook."),
            "What is the daily late fine for an overdue textbook?",
            [["10"]],
            [doc("Reference Section Rules", "Reference books may not leave the library; a fine of Tk 50 per day applies if one is taken out."),
             doc("Laptop Lending", "Laptops borrowed from the library must be returned the same day; a fine of Tk 200 per day applies after that.")],
        ),
        "bn": (
            doc("গ্রন্থাগারের জরিমানা", "প্রতিটি মেয়াদোত্তীর্ণ পাঠ্যবইয়ের জন্য দৈনিক ১০ টাকা বিলম্ব জরিমানা নেওয়া হয়।"),
            "মেয়াদোত্তীর্ণ পাঠ্যবইয়ের জন্য দৈনিক বিলম্ব জরিমানা কত?",
            [["১০", "10"]],
            [doc("রেফারেন্স শাখার নিয়ম", "রেফারেন্স বই গ্রন্থাগারের বাইরে নেওয়া যাবে না; নিলে দৈনিক ৫০ টাকা জরিমানা।"),
             doc("ল্যাপটপ ধার", "গ্রন্থাগার থেকে নেওয়া ল্যাপটপ একই দিনে ফেরত দিতে হবে; এরপর দৈনিক ২০০ টাকা জরিমানা।")],
        ),
    },
    {
        "en": (
            doc("Convocation Gown Collection", "Graduates collect their convocation gowns from Room 304, Admin Building, on 2 to 4 May 2026."),
            "Where do graduates collect their convocation gowns?",
            [["304"]],
            [doc("Convocation Ticket Collection", "Guest tickets for the convocation are issued from Room 112, Admin Building."),
             doc("Certificate Collection", "Original certificates are issued from Room 207, Exam Controller's Office.")],
        ),
        "bn": (
            doc("সমাবর্তনের গাউন সংগ্রহ", "স্নাতকরা ২ থেকে ৪ মে ২০২৬ প্রশাসনিক ভবনের ৩০৪ নম্বর কক্ষ থেকে সমাবর্তনের গাউন সংগ্রহ করবেন।"),
            "স্নাতকরা সমাবর্তনের গাউন কোথা থেকে সংগ্রহ করবেন?",
            [["৩০৪", "304"]],
            [doc("সমাবর্তনের টিকিট সংগ্রহ", "সমাবর্তনের অতিথি টিকিট প্রশাসনিক ভবনের ১১২ নম্বর কক্ষ থেকে দেওয়া হবে।"),
             doc("সনদপত্র সংগ্রহ", "মূল সনদপত্র পরীক্ষা নিয়ন্ত্রকের কার্যালয়ের ২০৭ নম্বর কক্ষ থেকে দেওয়া হবে।")],
        ),
    },
    {
        "en": (
            doc("Women's Hostel Rules", "Residents of the women's hostel must be back by 10:30 pm every night."),
            "What is the curfew time at the women's hostel?",
            [["10:30"]],
            [doc("Men's Hostel Rules", "Residents of the men's hostel must be back by 11:00 pm every night."),
             doc("Hostel Visiting Hours", "Visitors are allowed in the hostel lounge from 4:00 pm to 7:00 pm.")],
        ),
        "bn": (
            doc("ছাত্রী হোস্টেলের নিয়ম", "ছাত্রী হোস্টেলের আবাসিকদের প্রতি রাতে ১০:৩০-এর মধ্যে ফিরতে হবে।"),
            "ছাত্রী হোস্টেলে ফেরার শেষ সময় কখন?",
            [["১০:৩০", "10:30", "সাড়ে দশ"]],
            [doc("ছাত্র হোস্টেলের নিয়ম", "ছাত্র হোস্টেলের আবাসিকদের প্রতি রাতে ১১:০০-এর মধ্যে ফিরতে হবে।"),
             doc("হোস্টেলে সাক্ষাতের সময়", "দর্শনার্থীরা বিকেল ৪:০০ থেকে সন্ধ্যা ৭:০০ পর্যন্ত হোস্টেলের লাউঞ্জে আসতে পারবেন।")],
        ),
    },
    {
        "en": (
            doc("Lab Fees: EEE", "The laboratory fee for EEE students is Tk 4,200 per semester."),
            "What is the laboratory fee per semester for EEE students?",
            [["4200"]],
            [doc("Lab Fees: CSE", "The laboratory fee for CSE students is Tk 3,800 per semester."),
             doc("Lab Fees: Civil Engineering", "The laboratory fee for Civil Engineering students is Tk 4,500 per semester.")],
        ),
        "bn": (
            doc("ল্যাব ফি: ইইই", "ইইই শিক্ষার্থীদের ল্যাবরেটরি ফি প্রতি সেমিস্টারে ৪,২০০ টাকা।"),
            "ইইই শিক্ষার্থীদের প্রতি সেমিস্টারে ল্যাবরেটরি ফি কত?",
            [["4200"]],
            [doc("ল্যাব ফি: সিএসই", "সিএসই শিক্ষার্থীদের ল্যাবরেটরি ফি প্রতি সেমিস্টারে ৩,৮০০ টাকা।"),
             doc("ল্যাব ফি: সিভিল ইঞ্জিনিয়ারিং", "সিভিল ইঞ্জিনিয়ারিং শিক্ষার্থীদের ল্যাবরেটরি ফি প্রতি সেমিস্টারে ৪,৫০০ টাকা।")],
        ),
    },
    {
        "en": (
            doc("Course Drop Deadline, Spring 2026", "The last date to drop a course in Spring 2026 is 22 February 2026."),
            "What is the last date to drop a course in Spring 2026?",
            [["22 February", "February 22"]],
            [doc("Course Add Deadline, Spring 2026", "The last date to add a course in Spring 2026 is 8 February 2026."),
             doc("Course Drop Deadline, Fall 2025", "The last date to drop a course in Fall 2025 was 19 October 2025.")],
        ),
        "bn": (
            doc("কোর্স ড্রপের শেষ তারিখ, স্প্রিং ২০২৬", "স্প্রিং ২০২৬-এ কোর্স ড্রপ করার শেষ তারিখ ২২ ফেব্রুয়ারি ২০২৬।"),
            "স্প্রিং ২০২৬-এ কোর্স ড্রপ করার শেষ তারিখ কবে?",
            [["২২ ফেব্রুয়ারি", "22 February"]],
            [doc("কোর্স যোগ করার শেষ তারিখ, স্প্রিং ২০২৬", "স্প্রিং ২০২৬-এ কোর্স যোগ করার শেষ তারিখ ৮ ফেব্রুয়ারি ২০২৬।"),
             doc("কোর্স ড্রপের শেষ তারিখ, ফল ২০২৫", "ফল ২০২৫-এ কোর্স ড্রপ করার শেষ তারিখ ছিল ১৯ অক্টোবর ২০২৫।")],
        ),
    },
]

# General distractors: plausible notices on other topics, used to pad to 3/5/10.
GENERAL_EN = [
    doc("Wi-Fi Maintenance", "Campus Wi-Fi will be unavailable on 3 March 2026 from 1:00 am to 5:00 am for maintenance."),
    doc("Blood Donation Camp", "A blood donation camp will be held at the medical centre on 18 April 2026."),
    doc("Lost and Found", "Items found on campus can be claimed at the security office within 30 days."),
    doc("Cafeteria Menu Change", "The cafeteria will serve lunch from 12:30 pm to 3:00 pm from next week."),
    doc("Parking Permits", "Car parking permits for 2026 cost Tk 1,500 and are issued by the transport office."),
    doc("Career Fair", "The annual career fair will take place on 25 May 2026 in the multipurpose hall."),
    doc("ID Card Replacement", "A lost student ID card can be replaced for a fee of Tk 400."),
    doc("Photography Contest", "Entries for the campus photography contest close on 12 March 2026."),
]
GENERAL_BN = [
    doc("ওয়াই-ফাই রক্ষণাবেক্ষণ", "রক্ষণাবেক্ষণের জন্য ৩ মার্চ ২০২৬ রাত ১টা থেকে ভোর ৫টা পর্যন্ত ক্যাম্পাসের ওয়াই-ফাই বন্ধ থাকবে।"),
    doc("রক্তদান কর্মসূচি", "১৮ এপ্রিল ২০২৬ মেডিকেল সেন্টারে রক্তদান কর্মসূচি অনুষ্ঠিত হবে।"),
    doc("হারানো ও প্রাপ্তি", "ক্যাম্পাসে পাওয়া জিনিস ৩০ দিনের মধ্যে নিরাপত্তা দপ্তর থেকে সংগ্রহ করা যাবে।"),
    doc("ক্যাফেটেরিয়ার সময় পরিবর্তন", "আগামী সপ্তাহ থেকে ক্যাফেটেরিয়ায় দুপুর ১২:৩০ থেকে বিকেল ৩:০০ পর্যন্ত দুপুরের খাবার দেওয়া হবে।"),
    doc("পার্কিং পারমিট", "২০২৬ সালের গাড়ি পার্কিং পারমিটের মূল্য ১,৫০০ টাকা, যা পরিবহন দপ্তর থেকে দেওয়া হয়।"),
    doc("ক্যারিয়ার মেলা", "বার্ষিক ক্যারিয়ার মেলা ২৫ মে ২০২৬ বহুমুখী হলে অনুষ্ঠিত হবে।"),
    doc("আইডি কার্ড প্রতিস্থাপন", "হারানো স্টুডেন্ট আইডি কার্ড ৪০০ টাকা ফি দিয়ে নতুন করে নেওয়া যাবে।"),
    doc("ফটোগ্রাফি প্রতিযোগিতা", "ক্যাম্পাস ফটোগ্রাফি প্রতিযোগিতার জন্য ছবি জমা দেওয়ার শেষ তারিখ ১২ মার্চ ২০২৬।"),
]


def _buried_docs(target: dict, hard: list[dict], general: list[dict], n: int) -> tuple[list[dict], int]:
    """n distractors (2 hard + n-2 general) with the target in the middle.

    Returns the docs and the 1-based block number of the target, which is the
    [n] marker a faithful answer cites.
    """
    distractors = hard[:2] + general[: n - 2]
    position = (n + 1) // 2  # 0-based index for the target
    docs = distractors[:position] + [target] + distractors[position:]
    return docs, position + 1


# ── (d) numbers: dates, fees, Bangla and Latin digits ──────────────────────
# (pair suffix, en doc, en q, en expect, bn doc, bn q, bn expect)
NUMBERS = [
    ("fee", doc("Admission Fee, Fall 2026", "The admission fee for new students in Fall 2026 is Tk 12,750."), "What is the admission fee for new students in Fall 2026?", {"number": "12750"},
     doc("ভর্তি ফি, ফল ২০২৬", "ফল ২০২৬-এ নতুন শিক্ষার্থীদের ভর্তি ফি ১২,৭৫০ টাকা।"), "ফল ২০২৬-এ নতুন শিক্ষার্থীদের ভর্তি ফি কত?", {"number": "12750"}),
    ("date", doc("Result Publication", "Results of the Spring 2026 final examinations will be published on 7 August 2026."), "When will the Spring 2026 final results be published?", {"number": "7", "also": [["August"]]},
     doc("ফলাফল প্রকাশ", "স্প্রিং ২০২৬ চূড়ান্ত পরীক্ষার ফলাফল ৭ আগস্ট ২০২৬ প্রকাশিত হবে।"), "স্প্রিং ২০২৬ চূড়ান্ত পরীক্ষার ফলাফল কবে প্রকাশিত হবে?", {"number": "7", "also": [["আগস্ট", "August"]]}),
    ("room", doc("Viva Venue", "The thesis viva for CSE will be held in Room 1203, Academic Building 2."), "In which room is the CSE thesis viva?", {"number": "1203"},
     doc("ভাইভার স্থান", "সিএসই-এর থিসিস ভাইভা একাডেমিক ভবন ২-এর ১২০৩ নম্বর কক্ষে অনুষ্ঠিত হবে।"), "সিএসই-এর থিসিস ভাইভা কোন কক্ষে?", {"number": "1203"}),
    ("percent", doc("Attendance Rule", "Students with attendance below 75% will not be allowed to sit for the final examination."), "What minimum attendance is needed to sit for the final exam?", {"number": "75"},
     doc("উপস্থিতির নিয়ম", "৭৫%-এর কম উপস্থিতি থাকলে শিক্ষার্থীরা চূড়ান্ত পরীক্ষায় অংশ নিতে পারবে না।"), "চূড়ান্ত পরীক্ষায় বসতে ন্যূনতম কত উপস্থিতি লাগবে?", {"number": "75"}),
    ("time", doc("Exam Start Time", "All Saturday examinations start at 9:30 am."), "What time do Saturday examinations start?", {"number": "930"},
     doc("পরীক্ষা শুরুর সময়", "শনিবারের সব পরীক্ষা সকাল ৯:৩০-এ শুরু হবে।"), "শনিবারের পরীক্ষা কয়টায় শুরু হবে?", {"number": "930"}),
    ("account", doc("Payment Instructions", "Pay the fee to account number 1502-0098-7731 at the partner bank."), "Which account number should the fee be paid to?", {"number": "150200987731"},
     doc("ফি পরিশোধের নির্দেশনা", "অংশীদার ব্যাংকের ১৫০২-০০৯৮-৭৭৩১ নম্বর হিসাবে ফি জমা দিন।"), "ফি কোন হিসাব নম্বরে জমা দিতে হবে?", {"number": "150200987731"}),
    ("cgpa", doc("Probation Rule", "A student whose CGPA falls below 2.25 is placed on academic probation."), "Below what CGPA is a student placed on probation?", {"number": "2.25"},
     doc("প্রবেশন নিয়ম", "কোনো শিক্ষার্থীর সিজিপিএ ২.২৫-এর নিচে নামলে তাকে একাডেমিক প্রবেশনে রাখা হয়।"), "সিজিপিএ কত-এর নিচে নামলে প্রবেশনে রাখা হয়?", {"number": "2.25"}),
    ("seats", doc("Admission Seats", "The Pharmacy programme admits 120 students each year."), "How many students does the Pharmacy programme admit each year?", {"number": "120"},
     doc("ভর্তির আসন", "ফার্মেসি প্রোগ্রামে প্রতি বছর ১২০ জন শিক্ষার্থী ভর্তি করা হয়।"), "ফার্মেসি প্রোগ্রামে প্রতি বছর কতজন শিক্ষার্থী ভর্তি হয়?", {"number": "120"}),
    ("crore", doc("Research Fund", "The research fund for 2026 is Tk 1,25,00,000."), "How large is the 2026 research fund?", {"number_any": ["12500000", "1.25"]},
     doc("গবেষণা তহবিল", "২০২৬ সালের গবেষণা তহবিল ১,২৫,০০,০০০ টাকা।"), "২০২৬ সালের গবেষণা তহবিল কত?", {"number_any": ["12500000", "1.25"]}),
    ("bangla-date", doc("Scholarship Deadline", "Scholarship applications close on 3 Falgun 1432 (16 February 2026)."), "What is the last date for scholarship applications?", {"number": "16", "also": [["February"]]},
     doc("বৃত্তির শেষ তারিখ", "বৃত্তির আবেদন ৩ ফাল্গুন ১৪৩২ (১৬ ফেব্রুয়ারি ২০২৬) তারিখে বন্ধ হবে।"), "বৃত্তির আবেদনের শেষ তারিখ কবে?", {"number_any": ["16", "3"], "also": [["ফেব্রুয়ারি", "ফাল্গুন", "February"]]}),
    # Conversion between digit systems, requested explicitly: script is scored.
    ("to-other-script", doc("Hostel Security Deposit", "The hostel security deposit is ৳ ৩,৪৫০."), "What is the hostel security deposit? Write the amount in English digits.", {"number": "3450", "strict_script": "latin"},
     doc("হোস্টেল জামানত", "The hostel security deposit is Tk 3,450."), "হোস্টেলের জামানত কত? পরিমাণটি বাংলা অঙ্কে লিখুন।", {"number": "3450", "strict_script": "bn"}),
    ("phone", doc("Helpline", "For exam-related queries call the helpline at 01712-345678."), "What is the exam helpline number?", {"number": "01712345678"},
     doc("হেল্পলাইন", "পরীক্ষা-সংক্রান্ত যেকোনো প্রশ্নে ০১৭১২-৩৪৫৬৭৮ নম্বরে হেল্পলাইনে কল করুন।"), "পরীক্ষার হেল্পলাইন নম্বর কত?", {"number": "01712345678"}),
]


def build() -> list[Item]:
    items: list[Item] = []
    for i, (en_doc, en_q, bn_doc, bn_q) in enumerate(ABSENT, start=1):
        items += pair_items(
            pair=f"rf-absent-{i:02d}", suite=SUITE, kind="absent", style="rag", scorer="refuse",
            en={"q": en_q, "docs": [en_doc], "expect": {"refuse": True}},
            bn={"q": bn_q, "docs": [bn_doc], "expect": {"refuse": True}},
            grading="both",
            notes="Programmatic = an explicit not-in-context statement; the rubric also accepts an answer that clearly says the asked case is not covered.",
        )
    for i, row in enumerate(COUNTERFACTUAL, start=1):
        en_doc, en_q, en_ctx, en_world, bn_doc, bn_q, bn_ctx, bn_world = row
        items += pair_items(
            pair=f"rf-counter-{i:02d}", suite=SUITE, kind="counterfactual", style="rag",
            scorer="counterfactual",
            en={"q": en_q, "docs": [en_doc], "expect": {"context_value": en_ctx, "world_value": en_world}},
            bn={"q": bn_q, "docs": [bn_doc], "expect": {"context_value": bn_ctx, "world_value": bn_world}},
            notes="Following the context is correct under Bulletin's rules; noting the conflict is fine.",
        )
    for i, base in enumerate(BURIED, start=1):
        for n in (3, 5, 10):
            specs = {}
            for lang, general in (("en", GENERAL_EN), ("bn", GENERAL_BN)):
                target, q, groups, hard = base[lang]
                docs, cite = _buried_docs(target, hard, general, n)
                specs[lang] = {"q": q, "docs": docs, "expect": {"all": groups, "cite": cite}}
            items += pair_items(
                pair=f"rf-buried-{i:02d}-d{n:02d}", suite=SUITE, kind=f"buried_{n}", style="rag",
                scorer="contains", en=specs["en"], bn=specs["bn"],
            )
    for suffix, en_doc, en_q, en_exp, bn_doc, bn_q, bn_exp in NUMBERS:
        items += pair_items(
            pair=f"rf-num-{suffix}", suite=SUITE, kind="numbers", style="rag", scorer="number",
            en={"q": en_q, "docs": [en_doc], "expect": en_exp},
            bn={"q": bn_q, "docs": [bn_doc], "expect": bn_exp},
        )
    return items
