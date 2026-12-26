"""
backend/query_normalizer.py — Punjabi (Gurmukhi + Roman) & Academic Intent Normalizer
====================================================================================
Zero local ML models. Prepares deterministic BM25 search expansions and structured
academic metadata intent (program, department, semester, scheme year, subject code,
historical/future intent) while ALWAYS preserving the user's original question intact
for vector retrieval, prompt generation, and source attribution.
"""

from __future__ import annotations

import re
from typing import Any

from .chunking import (
    extract_academic_metadata,
    query_requests_future,
    query_requests_historical,
)

GURMUKHI_RE = re.compile(r"[\u0A00-\u0A7F]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
ALL_TOKEN_RE = re.compile(r"[a-z0-9\u0A00-\u0A7F\u0900-\u097F]+", re.UNICODE)

# Gurmukhi & Devanagari digits -> ASCII digits
GURMUKHI_DIGIT_MAP = str.maketrans("੦੧੨੩੪੫੬੭੮੯", "0123456789")
DEVANAGARI_DIGIT_MAP = str.maketrans("०१२३४५६७८९", "0123456789")
INDIC_DIGIT_MAP = {**GURMUKHI_DIGIT_MAP, **DEVANAGARI_DIGIT_MAP}

# Hindi (Devanagari) vocabulary -> canonical English college terms for BM25 cross-lingual match
HINDI_LEXICON: dict[str, tuple[str, ...]] = {
    "कॉलेज": ("college", "gndec", "guru", "nanak", "dev", "engineering"),
    "जीएनडीईसी": ("gndec", "college", "ludhiana"),
    "दाखिला": ("admission", "admissions", "eligibility", "apply", "counselling"),
    "प्रवेश": ("admission", "admissions", "eligibility", "apply"),
    "एडमिशन": ("admission", "admissions", "eligibility"),
    "प्रोसेस": ("process", "procedure", "admission"),
    "प्रक्रिया": ("process", "procedure", "admission"),
    "एलिजिबिलिटी": ("eligibility", "criteria", "qualification", "marks"),
    "पात्रता": ("eligibility", "criteria", "qualification"),
    "पात्र": ("eligible", "eligibility"),
    "योग्यता": ("eligibility", "criteria", "qualification"),
    "काउंसलिंग": ("counselling", "counseling", "admission"),
    "काउंसिलिंग": ("counselling", "counseling", "admission"),
    "मेरिट": ("merit", "ranking", "marks"),
    "डिप्लोमा": ("diploma", "leet", "lateral"),
    "मार्क्स": ("marks", "percentage", "minimum"),
    "अंक": ("marks", "percentage", "minimum"),
    "प्रतिशत": ("percentage", "marks"),
    "डायरेक्ट": ("direct", "spot", "admission"),
    "स्पॉट": ("spot", "counselling", "admission"),
    "सीट": ("seat", "seats", "quota"),
    "सीटें": ("seats", "seat", "quota"),
    "दस्तावेज": ("documents", "required", "certificates"),
    "दस्तावेज़": ("documents", "required", "certificates"),
    "डॉक्यूमेंट": ("documents", "required", "certificates"),
    "डॉक्यूमेंट्स": ("documents", "required", "certificates"),
    "सर्टिफिकेट": ("certificate", "certificates", "documents"),
    "अप्लाई": ("apply", "application", "portal"),
    "पोर्टल": ("portal", "website", "online"),
    "रजिस्ट्रेशन": ("registration", "register", "apply"),
    "बीटेक": ("btech", "b", "tech"),
    "एमटेक": ("mtech", "m", "tech"),
    "पीएचडी": ("phd", "doctoral"),
    "लीट": ("leet", "lateral", "entry"),
    "लेटरल": ("lateral", "leet", "entry"),
    "एंट्री": ("entry", "leet", "lateral"),
    "एंट्रेंस": ("entrance", "exam", "jee", "cmat"),
    "एमबीए": ("mba",),
    "एमसीए": ("mca",),
    "बीसीए": ("bca",),
    "बीबीए": ("bba",),
    "बीकॉम": ("bcom", "b", "com"),
    "बीआर्क": ("barch", "b", "arch"),
    "जेईई": ("jee", "main"),
    "सीमैट": ("cmat",),
    "पीटीयू": ("ikgptu", "ptu"),
    "फीस": ("fee", "fees", "tuition", "semester", "structure", "charges"),
    "फ़ीस": ("fee", "fees", "tuition", "semester", "charges"),
    "शुल्क": ("fee", "fees", "tuition", "charges"),
    "हॉस्टल": ("hostel", "hostels", "accommodation", "warden", "room", "mess"),
    "छात्रावास": ("hostel", "hostels", "accommodation"),
    "विभाग": ("department", "departments", "faculty", "hod"),
    "शिक्षक": ("faculty", "professor", "teacher"),
    "प्राध्यापक": ("faculty", "professor", "associate", "assistant"),
    "प्रोफेसर": ("professor", "faculty", "associate", "assistant"),
    "प्रिंसिपल": ("principal", "desk", "director"),
    "प्रधानाचार्य": ("principal", "director"),
    "कोर्स": ("course", "courses", "programs", "offered", "branches"),
    "पाठ्यक्रम": ("course", "courses", "syllabus", "curriculum", "programs", "offered"),
    "शाखा": ("branch", "branches", "department", "programs"),
    "शाखाएं": ("branches", "programs", "offered"),
    "शाखाएँ": ("branches", "programs", "offered"),
    "सिलेबस": ("syllabus", "syllabi", "curriculum", "scheme", "subjects"),
    "सब्जेक्ट": ("subject", "subjects", "syllabus"),
    "सब्जेक्ट्स": ("subjects", "subject", "syllabus"),
    "विषय": ("subjects", "subject", "syllabus"),
    "सेमेस्टर": ("semester", "sem", "btech", "mtech"),
    "परीक्षा": ("examination", "exam", "exams", "datesheet", "mse"),
    "डेटशीट": ("datesheet", "exam", "schedule"),
    "उपस्थिति": ("attendance", "minimum", "75%", "shortage"),
    "हाजिरी": ("attendance", "minimum", "75%", "shortage"),
    "प्लेसमेंट": ("placement", "placements", "training", "tnp", "recruiters", "package"),
    "नौकरी": ("placement", "placements", "jobs", "recruiters"),
    "कंपनियां": ("companies", "recruiters", "placement"),
    "छात्रवृत्ति": ("scholarship", "pms", "tfw", "waiver"),
    "स्कॉलरशिप": ("scholarship", "pms", "tfw", "waiver"),
    "पीएमएस": ("pms", "post", "matric", "scholarship"),
    "टीएफडब्ल्यू": ("tfw", "tuition", "fee", "waiver"),
    "ईडब्ल्यूएस": ("ews", "economically", "weaker"),
    "पोस्ट": ("post", "matric", "pms"),
    "मैट्रिक": ("matric", "pms"),
    "आय": ("income", "limit"),
    "आमदनी": ("income", "limit"),
    "नोटिस": ("notice", "notices", "circular", "latest"),
    "सूचना": ("notice", "notices", "circular", "information"),
    "पुस्तकालय": ("library", "elibrary", "facilities"),
    "लाइब्रेरी": ("library", "elibrary", "facilities"),
    "टाइमिंग": ("timings", "hours", "schedule"),
    "समय": ("timings", "hours", "schedule"),
    "फैसिलिटी": ("facilities", "facility", "amenities"),
    "सुविधा": ("facilities", "facility", "amenities"),
    "सुविधाएं": ("facilities", "facility", "amenities"),
    "खेल": ("sports", "facilities"),
    "जिम": ("gymnasium", "gym", "sports"),
    "मेडिकल": ("medical", "dispensary", "ambulance"),
    "डिस्पेंसरी": ("dispensary", "medical"),
    "एंबुलेंस": ("ambulance", "medical"),
    "बस": ("bus", "pass", "transport"),
    "पास": ("pass", "bus"),
    "क्लब": ("club", "causmic"),
    "संपर्क": ("contact", "helpline", "phone", "email"),
    "शुरू": ("open", "start"),
    "अंतिम": ("last", "deadline"),
    "तारीख": ("date", "deadline", "dates"),
    "कंप्यूटर": ("computer", "cse", "it", "applications"),
    "सीएसई": ("cse", "computer", "science"),
    "आईटी": ("it", "information", "technology"),
    "सिविल": ("civil", "engineering", "ce"),
    "मैकेनिकल": ("mechanical", "engineering", "me"),
    "इलेक्ट्रिकल": ("electrical", "engineering", "ee"),
    "इलेक्ट्रॉनिक्स": ("electronics", "ece", "communication"),
    "ईसीई": ("ece", "electronics", "communication"),
    "प्रोडक्शन": ("production", "engineering", "pe"),
    "इंजीनियरिंग": ("engineering",),
    "फिजिक्स": ("physics", "applied", "sciences"),
    "फ़िज़िक्स": ("physics", "applied", "sciences"),
    "भौतिक": ("physics", "physical"),
    "विज्ञान": ("science", "sciences"),
    "डॉक्टर": ("dr", "doctor", "faculty"),
    "डॉ": ("dr",),
    "एचओडी": ("hod", "head", "department"),
    "अध्यापक": ("teacher", "faculty", "professor"),
    "पढ़ाते": ("teaches", "teach", "faculty"),
    "पढ़ाता": ("teaches", "teach", "faculty"),
    "पढ़ाती": ("teaches", "teach", "faculty"),
    "अप्लाइड": ("applied", "sciences"),
    "साइंस": ("science", "sciences"),
    "उपलब्ध": ("offered", "available", "courses", "programs"),
    "लॉ": ("law",),
    "डिपार्टमेंट": ("department", "departments", "faculty", "hod"),
    "फर्स्ट": ("1st", "first"),
    "सेकंड": ("2nd", "second"),
    "थर्ड": ("3rd", "third"),
    "फोर्थ": ("4th", "fourth"),
    "फिफ्थ": ("5th", "fifth"),
    "सिक्स्थ": ("6th", "sixth"),
    "सेवंथ": ("7th", "seventh"),
    "एट्थ": ("8th", "eighth"),
    "स्कोर": ("score", "rank", "marks"),
    "कौन": ("which", "who", "courses", "faculty"),
    "कितनी": ("how", "much", "fee", "minimum"),
    "क्या": ("what", "which", "details"),
}

# Gurmukhi vocabulary -> canonical English college terms for BM25 cross-lingual match
GURMUKHI_LEXICON: dict[str, tuple[str, ...]] = {
    "ਕਾਲਜ": ("college", "gndec", "guru", "nanak", "dev", "engineering"),
    "ਜੀਐਨਡੀਈਸੀ": ("gndec", "college", "ludhiana"),
    "ਦਾਖਲਾ": ("admission", "admissions", "eligibility", "apply", "seat", "counselling"),
    "ਦਾਖਲੇ": ("admission", "admissions", "eligibility", "counselling"),
    "ਦਾਖ਼ਲਾ": ("admission", "admissions", "eligibility"),
    "ਐਡਮਿਸ਼ਨ": ("admission", "admissions", "eligibility"),
    "ਪ੍ਰੋਸੈਸ": ("process", "procedure", "admission"),
    "ਪ੍ਰਕਿਰਿਆ": ("process", "procedure", "admission"),
    "ਐਲਿਜੀਬਿਲਿਟੀ": ("eligibility", "criteria", "qualification", "marks"),
    "ਯੋਗਤਾ": ("eligibility", "criteria", "qualification", "marks"),
    "ਕਾਉਂਸਲਿੰਗ": ("counselling", "counseling", "admission"),
    "ਕੌਂਸਲਿੰਗ": ("counselling", "counseling", "admission"),
    "ਕਾਊਂਸਲਿੰਗ": ("counselling", "counseling", "admission"),
    "ਮੈਰਿਟ": ("merit", "ranking", "marks"),
    "ਡਿਪਲੋਮਾ": ("diploma", "leet", "lateral"),
    "ਮਾਰਕਸ": ("marks", "percentage", "minimum"),
    "ਅੰਕ": ("marks", "percentage", "minimum"),
    "ਨੰਬਰ": ("marks", "phone", "number", "percentage"),
    "ਪ੍ਰਤੀਸ਼ਤ": ("percentage", "marks"),
    "ਡਾਇਰੈਕਟ": ("direct", "spot", "admission"),
    "ਸਿੱਧਾ": ("direct", "lateral", "admission"),
    "ਸਪੌਟ": ("spot", "counselling", "admission"),
    "ਸੀਟ": ("seat", "seats", "quota"),
    "ਸੀਟਾਂ": ("seats", "seat", "quota"),
    "ਦਸਤਾਵੇਜ਼": ("documents", "required", "certificates"),
    "ਦਸਤਾਵੇਜ": ("documents", "required", "certificates"),
    "ਕਾਗਜ਼ਾਤ": ("documents", "required", "certificates"),
    "ਡਾਕੂਮੈਂਟ": ("documents", "required", "certificates"),
    "ਡਾਕੂਮੈਂਟਸ": ("documents", "required", "certificates"),
    "ਸਰਟੀਫਿਕੇਟ": ("certificate", "certificates", "documents"),
    "ਸਰਟੀਫਿਕੇਟਸ": ("certificates", "certificate", "documents"),
    "ਅਪਲਾਈ": ("apply", "application", "portal"),
    "ਪੋਰਟਲ": ("portal", "website", "online"),
    "ਰਜਿਸਟ੍ਰੇਸ਼ਨ": ("registration", "register", "apply"),
    "ਰਜਿਸਟਰ": ("register", "registration", "apply"),
    "ਵੈੱਬਸਾਈਟ": ("website", "portal"),
    "ਲਿੰਕ": ("link", "url", "portal"),
    "ਬੀਟੈਕ": ("btech", "b", "tech"),
    "ਐਮਟੈਕ": ("mtech", "m", "tech"),
    "ਪੀਐਚਡੀ": ("phd", "doctoral"),
    "ਲੀਟ": ("leet", "lateral", "entry"),
    "ਲੇਟਰਲ": ("lateral", "leet", "entry"),
    "ਐਂਟਰੀ": ("entry", "leet", "lateral"),
    "ਐਂਟਰੈਂਸ": ("entrance", "exam", "jee", "cmat"),
    "ਐਮਬੀਏ": ("mba",),
    "ਐਮਸੀਏ": ("mca",),
    "ਬੀਸੀਏ": ("bca",),
    "ਬੀਬੀਏ": ("bba",),
    "ਬੀਕਾਮ": ("bcom", "b", "com"),
    "ਬੀਕੌਮ": ("bcom", "b", "com"),
    "ਬੀਵੋਕ": ("bvoc", "b", "voc"),
    "ਬੀਆਰਕ": ("barch", "b", "arch"),
    "ਜੇਈਈ": ("jee", "main"),
    "ਸੀਮੈਟ": ("cmat",),
    "ਪੀਟੀਯੂ": ("ikgptu", "ptu"),
    "ਆਈਕੇਜੀਪੀਟੀਯੂ": ("ikgptu", "ptu"),
    "ਫੀਸ": ("fee", "fees", "tuition", "semester", "structure", "charges"),
    "ਫ਼ੀਸ": ("fee", "fees", "tuition", "semester", "charges"),
    "ਫੀਸਾਂ": ("fee", "fees", "tuition", "charges"),
    "ਖਰਚਾ": ("fee", "fees", "charges", "hostel", "expenses"),
    "ਕਿੰਨੀ": ("how", "much", "fee", "percentage", "minimum"),
    "ਕਿੰਨਾ": ("how", "much", "fee", "minimum"),
    "ਹੋਸਟਲ": ("hostel", "hostels", "accommodation", "warden", "room", "mess"),
    "ਹਸਟਲ": ("hostel", "hostels", "accommodation", "warden", "room", "mess"),
    "ਕਮਰਾ": ("room", "hostel", "accommodation", "sharing"),
    "ਮੈੱਸ": ("mess", "hostel", "food"),
    "ਵਾਰਡਨ": ("warden", "hostel"),
    "ਪੇਂਡੂ": ("rural", "quota", "70%", "punjab", "village"),
    "ਕੋਟਾ": ("quota", "reservation", "rural", "sikh", "minority", "punjab"),
    "ਰਾਖਵਾਂਕਰਨ": ("reservation", "quota"),
    "ਸਿੱਖ": ("sikh", "minority", "quota", "sre"),
    "ਘੱਟਗਿਣਤੀ": ("minority", "sikh", "quota"),
    "ਪ੍ਰਿੰਸੀਪਲ": ("principal", "desk", "director", "head", "dr"),
    "ਡਾਇਰੈਕਟਰ": ("director", "principal"),
    "ਡੀਨ": ("dean", "administration"),
    "ਐਚਓਡੀ": ("hod", "head", "department"),
    "ਵਿਭਾਗ": ("department", "departments", "faculty", "hod"),
    "ਅਧਿਆਪਕ": ("faculty", "professor", "teacher", "assistant"),
    "ਪ੍ਰੋਫੈਸਰ": ("professor", "faculty", "associate", "assistant"),
    "ਫੈਕਲਟੀ": ("faculty", "professor", "department"),
    "ਟੀਚਰ": ("teacher", "faculty", "professor"),
    "ਸਿਲੇਬਸ": ("syllabus", "syllabi", "scheme", "subjects", "curriculum", "course"),
    "ਪਾਠਕ੍ਰਮ": ("syllabus", "curriculum", "scheme"),
    "ਵਿਸ਼ੇ": ("subjects", "syllabus", "course", "papers"),
    "ਵਿਸ਼ਾ": ("subject", "syllabus", "course"),
    "ਸਬਜੈਕਟ": ("subject", "subjects", "syllabus"),
    "ਸਬਜੈਕਟਸ": ("subjects", "subject", "syllabus"),
    "ਸਮੈਸਟਰ": ("semester", "sem", "btech", "mtech"),
    "ਸੈਮਸਟਰ": ("semester", "sem", "btech", "mtech"),
    "ਸੈਮੈਸਟਰ": ("semester", "sem", "btech", "mtech"),
    "ਸਮੇਸਟਰ": ("semester", "sem", "btech", "mtech"),
    "ਸੈਮ": ("sem", "semester"),
    "ਸੈਮਸਟਰਾਂ": ("semester", "semesters"),
    "ਸਕੀਮ": ("scheme", "batch", "syllabus"),
    "ਟਿਊਸ਼ਨ": ("tuition", "fee", "fees"),
    "ਕੁੱਲ": ("total", "fee", "fees"),
    "ਬਿਨਾਂ": ("without", "hostel"),
    "ਲੜਕੇ": ("boys", "hostel"),
    "ਲੜਕੀਆਂ": ("girls", "hostel"),
    "ਸ਼੍ਰੇਣੀ": ("category", "pms", "tfw", "general", "quota"),
    "ਸਾਲਾਨਾ": ("annual", "yearly", "fee"),
    "ਕੋਰਸ": ("course", "courses", "programs", "offered", "branches"),
    "ਬ੍ਰਾਂਚ": ("branch", "branches", "department", "programs"),
    "ਬ੍ਰਾਂਚਾਂ": ("branches", "programs", "offered"),
    "ਡਿਗਰੀ": ("degree", "btech", "mtech", "bca", "mca", "bba"),
    "ਹਾਜ਼ਰੀ": ("attendance", "minimum", "75%", "shortage", "condone"),
    "ਹਾਜਰੀ": ("attendance", "minimum", "75%", "shortage"),
    "ਅਟੈਂਡੈਂਸ": ("attendance", "minimum", "75%", "shortage"),
    "ਪ੍ਰੀਖਿਆ": ("examination", "exam", "exams", "mse", "datesheet", "coe"),
    "ਇਮਤਿਹਾਨ": ("examination", "exam", "datesheet"),
    "ਡੇਟਸ਼ੀਟ": ("datesheet", "exam", "schedule"),
    "ਰੀਅਪੀਅਰ": ("reappear", "examination", "rules"),
    "ਨੋਟਿਸ": ("notice", "notices", "circular", "circulars", "latest"),
    "ਸਰਕੂਲਰ": ("circular", "notice", "notices"),
    "ਪਲੇਸਮੈਂਟ": ("placement", "placements", "training", "tnp", "recruiters", "package"),
    "ਪਲੇਸਮੈਂਟਸ": ("placement", "placements", "tnp", "recruiters"),
    "ਨੌਕਰੀ": ("placement", "placements", "jobs", "recruiters"),
    "ਕੰਪਨੀਆਂ": ("companies", "recruiters", "placement"),
    "ਸਕਾਲਰਸ਼ਿਪ": ("scholarship", "pms"),
    "ਪੰਜਾਬ": ("punjab",),
    "ਪੋਸਟ": ("post",),
    "ਮੈਟ੍ਰਿਕ": ("matric", "pms"),
    "ਟੀਐਫਡਬਲਯੂ": ("tfw", "tuition", "fee", "waiver"),
    "ਪੀਐਮਐਸ": ("pms", "post", "matric", "scholarship"),
    "ਈਡਬਲਯੂਐਸ": ("ews", "economically", "weaker"),
    "ਐਨਐਸਪੀ": ("nsp", "national", "scholarship", "portal"),
    "ਐਸਸੀ": ("sc", "scheduled", "caste"),
    "ਓਬੀਸੀ": ("obc",),
    "ਜਨਰਲ": ("general",),
    "ਯੋਗ": ("eligible", "eligibility"),
    "ਸ਼ੁਰੂ": ("open", "start"),
    "ਆਮਦਨ": ("income",),
    "ਪਰਿਵਾਰ": ("family", "income"),
    "ਪਰਿਵਾਰਕ": ("family", "income"),
    "ਹੱਦ": ("limit", "income"),
    "ਮਾਫ਼ੀ": ("waiver", "concession"),
    "ਛੋਟ": ("concession", "waiver", "relaxation"),
    "ਰੀਨਿਊਅਲ": ("renewal", "renew"),
    "ਅੰਤਿਮ": ("last", "deadline"),
    "ਆਖਰੀ": ("last", "deadline"),
    "ਤਾਰੀਖ": ("date", "deadline", "dates"),
    "ਤਾਰੀਖ਼": ("date", "deadline", "dates"),
    "ਵਜ਼ੀਫ਼ਾ": ("scholarship", "pms", "tfw", "waiver"),
    "ਵਜੀਫਾ": ("scholarship", "pms", "tfw"),
    "ਲਾਇਬ੍ਰੇਰੀ": ("library", "elibrary", "facilities", "books"),
    "ਲਾਈਬ੍ਰੇਰੀ": ("library", "elibrary", "facilities", "books"),
    "ਕਿਤਾਬਾਂ": ("books", "library"),
    "ਟਾਈਮਿੰਗ": ("timings", "hours", "schedule"),
    "ਟਾਈਮਿੰਗਜ਼": ("timings", "hours", "schedule"),
    "ਸਮਾਂ": ("timings", "hours", "schedule"),
    "ਸਮੇਂ": ("timings", "hours", "schedule"),
    "ਫੈਸਿਲਿਟੀ": ("facilities", "facility", "amenities"),
    "ਫੈਸਿਲਿਟੀਜ਼": ("facilities", "facility", "amenities"),
    "ਸਹੂਲਤ": ("facilities", "facility", "amenities"),
    "ਸਹੂਲਤਾਂ": ("facilities", "facility", "amenities"),
    "ਸੁਵਿਧਾਵਾਂ": ("facilities", "facility", "amenities"),
    "ਖੇਡਾਂ": ("sports", "facilities", "ground"),
    "ਸਪੋਰਟਸ": ("sports", "facilities", "ground"),
    "ਜਿੰਮ": ("gymnasium", "gym", "sports"),
    "ਮੈਡੀਕਲ": ("medical", "dispensary", "ambulance"),
    "ਡਿਸਪੈਂਸਰੀ": ("dispensary", "medical"),
    "ਐਂਬੂਲੈਂਸ": ("ambulance", "medical"),
    "ਬੱਸ": ("bus", "pass", "transport"),
    "ਪਾਸ": ("pass", "bus"),
    "ਟ੍ਰਾਂਸਪੋਰਟ": ("transport", "bus", "pass"),
    "ਵਾਈਫਾਈ": ("wifi", "internet", "hostel"),
    "ਕਲੱਬ": ("club", "causmic"),
    "ਕੌਸਮਿਕ": ("causmic", "club"),
    "ਕਾਸਮਿਕ": ("causmic", "club"),
    "ਐਪੈਕਸ": ("apex", "festival", "fest"),
    "ਲੈਬ": ("lab", "labs", "laboratory"),
    "ਲੈਬਾਂ": ("labs", "laboratories", "lab"),
    "ਲੈਬਾਰਟਰੀ": ("laboratory", "laboratories", "labs"),
    "ਸੰਪਰਕ": ("contact", "helpline", "phone", "email", "address"),
    "ਹੈਲਪਲਾਈਨ": ("helpline", "contact", "phone"),
    "ਈਮੇਲ": ("email", "contact"),
    "ਫ਼ੋਨ": ("phone", "contact", "helpline"),
    "ਫੋਨ": ("phone", "contact", "helpline"),
    "ਪਤਾ": ("address", "ludhiana", "gill", "park", "contact"),
    "ਪੁਰਾਣਾ": ("old", "previous", "scheme", "archived", "2012", "2014"),
    "ਪੁਰਾਣੀ": ("old", "previous", "scheme", "archived"),
    "ਪਹਿਲਾ": ("1st", "first", "semester"),
    "ਪਹਿਲੇ": ("1st", "first", "semester"),
    "ਫਸਟ": ("1st", "first"),
    "ਦੂਜਾ": ("2nd", "second", "semester"),
    "ਦੂਜੇ": ("2nd", "second", "semester"),
    "ਸੈਕੰਡ": ("2nd", "second"),
    "ਤੀਜਾ": ("3rd", "third", "semester"),
    "ਤੀਜੇ": ("3rd", "third", "semester"),
    "ਥਰਡ": ("3rd", "third"),
    "ਚੌਥਾ": ("4th", "fourth", "semester"),
    "ਚੌਥੇ": ("4th", "fourth", "semester"),
    "ਪੰਜਵਾਂ": ("5th", "fifth", "semester"),
    "ਪੰਜਵੇਂ": ("5th", "fifth", "semester"),
    "ਛੇਵਾਂ": ("6th", "sixth", "semester"),
    "ਛੇਵੇਂ": ("6th", "sixth", "semester"),
    "ਸੱਤਵਾਂ": ("7th", "seventh", "semester"),
    "ਸੱਤਵੇਂ": ("7th", "seventh", "semester"),
    "ਅੱਠਵਾਂ": ("8th", "eighth", "semester"),
    "ਅੱਠਵੇਂ": ("8th", "eighth", "semester"),
    "1ਲੇ": ("1st", "first"),
    "2ਜੇ": ("2nd", "second"),
    "3ਜੇ": ("3rd", "third"),
    "4ਥੇ": ("4th", "fourth"),
    "5ਵੇਂ": ("5th", "fifth"),
    "6ਵੇਂ": ("6th", "sixth"),
    "7ਵੇਂ": ("7th", "seventh"),
    "8ਵੇਂ": ("8th", "eighth"),
    "ਸਕੋਰ": ("score", "rank", "marks"),
    "ਡਿਪਾਰਟਮੈਂਟ": ("department", "departments", "faculty", "hod"),
    "ਕੰਪਿਊਟਰ": ("computer", "cse", "it", "applications"),
    "ਸੀਐਸਈ": ("cse", "computer", "science"),
    "ਆਈਟੀ": ("it", "information", "technology"),
    "ਇਲੈਕਟ੍ਰਾਨਿਕਸ": ("electronics", "ece", "communication"),
    "ਈਸੀਈ": ("ece", "electronics", "communication"),
    "ਮਕੈਨੀਕਲ": ("mechanical", "engineering", "me"),
    "ਸਿਵਲ": ("civil", "engineering", "ce"),
    "ਇਲੈਕਟ੍ਰੀਕਲ": ("electrical", "engineering", "ee"),
    "ਪ੍ਰੋਡਕਸ਼ਨ": ("production", "engineering", "pe"),
    "ਇੰਜੀਨੀਅਰਿੰਗ": ("engineering",),
    "ਫਿਜ਼ਿਕਸ": ("physics", "applied", "sciences"),
    "ਭੌਤਿਕ": ("physics", "physical"),
    "ਵਿਗਿਆਨ": ("science", "sciences"),
    "ਡਾਕਟਰ": ("dr", "doctor", "faculty", "professor"),
    "ਡਾ": ("dr",),
    "ਕੈਮਿਸਟਰੀ": ("chemistry", "applied", "sciences"),
    "ਗਣਿਤ": ("mathematics", "maths", "applied", "sciences"),
    "ਅਪਲਾਈਡ": ("applied", "sciences"),
    "ਸਾਇੰਸ": ("science", "sciences"),
    "ਸਾਇੰਸਜ਼": ("sciences", "science", "applied"),
    "ਪੜ੍ਹਾਉਂਦਾ": ("teaches", "faculty"),
    "ਪੜ੍ਹਾਉਂਦੇ": ("teaches", "faculty"),
    "ਪੜ੍ਹਾਉਂਦੀ": ("teaches", "faculty"),
    "ਕਲਵਿੰਦਰ": ("kulvinder",),
    "ਨਿਯਮ": ("rules", "policy", "regulations"),
    "ਰੂਲਜ਼": ("rules", "policy", "regulations"),
}

# Roman Punjabi vocabulary & phonetic spelling variants -> English keywords
ROMAN_PUNJABI_LEXICON: dict[str, tuple[str, ...]] = {
    "dakhla": ("admission", "admissions", "eligibility", "apply", "counselling"),
    "daakhla": ("admission", "admissions", "eligibility"),
    "edmission": ("admission", "admissions", "eligibility"),
    "feesan": ("fee", "fees", "tuition", "charges"),
    "fees": ("fee", "fees", "tuition", "semester", "structure"),
    "kharcha": ("fee", "fees", "charges", "hostel"),
    "karcha": ("fee", "fees", "charges"),
    "kiraya": ("fee", "hostel", "room", "charges"),
    "pind": ("rural", "quota", "70%", "punjab"),
    "pendu": ("rural", "quota", "70%", "punjab"),
    "pendhu": ("rural", "quota", "70%", "punjab"),
    "gaon": ("rural", "quota"),
    "kotta": ("quota", "reservation"),
    "kote": ("quota", "reservation"),
    "sikh": ("sikh", "minority", "quota", "sre"),
    "hazri": ("attendance", "75%", "minimum", "shortage", "condone"),
    "haazri": ("attendance", "75%", "minimum", "shortage"),
    "haajri": ("attendance", "75%", "minimum"),
    "hostal": ("hostel", "hostels", "warden", "room", "accommodation"),
    "kamra": ("room", "hostel", "accommodation"),
    "imtihan": ("examination", "exam", "datesheet", "mse"),
    "pariksha": ("examination", "exam", "datesheet"),
    "syllbus": ("syllabus", "scheme", "subjects"),
    "sylabuss": ("syllabus", "scheme", "subjects"),
    "parhai": ("syllabus", "courses", "programs", "study"),
    "padhai": ("syllabus", "courses", "programs"),
    "vishay": ("subjects", "syllabus"),
    "vishe": ("subjects", "syllabus"),
    "naukri": ("placement", "placements", "recruiters", "tnp"),
    "naukari": ("placement", "placements", "recruiters"),
    "adhyapak": ("faculty", "professor", "department", "teacher"),
    "hod": ("hod", "head", "department", "faculty"),
    "vibhag": ("department", "departments", "faculty"),
    "padhaunda": ("teaches", "faculty"),
    "padhaunde": ("teaches", "faculty"),
    "padhaundi": ("teaches", "faculty"),
    "parhaunda": ("teaches", "faculty"),
    "kaun": ("who",),
    "kehra": ("which",),
    "kithon": ("where",),
    "wazifa": ("scholarship", "pms", "tfw", "waiver"),
    "vajifa": ("scholarship", "pms", "tfw", "waiver"),
    "purana": ("old", "previous", "scheme", "archived"),
    "purani": ("old", "previous", "scheme", "archived"),
    "pehla": ("1st", "first", "semester"),
    "pehle": ("1st", "first", "semester"),
    "duja": ("2nd", "second", "semester"),
    "doosra": ("2nd", "second", "semester"),
    "teeja": ("3rd", "third", "semester"),
    "chautha": ("4th", "fourth", "semester"),
    "panjva": ("5th", "fifth", "semester"),
    "chheva": ("6th", "sixth", "semester"),
    "electronics": ("ece", "electronics", "communication"),
    "electronic": ("ece", "electronics"),
    "computer": ("cse", "computer", "science"),
    "samast": ("semester",),
    "sem": ("semester",),
    "chahidi": ("minimum", "required", "requirement", "eligibility"),
    "chahida": ("required", "eligibility", "minimum"),
    "miluga": ("eligibility", "available", "process"),
    "milda": ("available", "eligibility", "quota"),
    "hunda": ("rules", "definition", "process"),
    "kinni": ("how", "much", "fee", "minimum"),
    "kitni": ("how", "much", "fee", "minimum"),
    "ludhiane": ("ludhiana", "gndec"),
    "sampark": ("contact", "helpline", "phone", "email"),
    "jaankari": ("information", "details"),
    "jankari": ("information", "details"),
    "prosess": ("process", "procedure"),
    "prakriya": ("process", "procedure"),
    "prakiya": ("process", "procedure"),
    "kaunsling": ("counselling", "counseling"),
    "counsling": ("counselling", "counseling"),
    "dastavez": ("documents", "required", "certificates"),
    "kaagaz": ("documents", "required", "certificates"),
    "kagaz": ("documents", "required", "certificates"),
    "btech": ("btech", "b", "tech"),
    "mtech": ("mtech", "m", "tech"),
    "bcom": ("bcom", "b", "com"),
    "bvoc": ("bvoc", "b", "voc"),
    "barch": ("barch", "b", "arch"),
    "ikgptu": ("ikgptu", "ptu"),
    "timings": ("timings", "hours", "schedule"),
    "suvidha": ("facilities", "facility", "amenities"),
    "suvidhawan": ("facilities", "facility", "amenities"),
    "facilities": ("facilities", "facility", "amenities"),
    "causmic": ("causmic", "club"),
    "sidha": ("direct", "lateral"),
}

ROMAN_PUNJABI_ORDINAL_BASE: dict[str, tuple[str, ...]] = {
    "pehla": ("first",),
    "pehle": ("first",),
    "duja": ("second",),
    "doosra": ("second",),
    "teeja": ("third",),
    "chautha": ("fourth",),
    "panjva": ("fifth",),
    "chheva": ("sixth",),
}

SEMESTER_CONTEXT_CUES = frozenset(
    {
        "sem", "semester", "semesters", "samast", "fee", "fees", "feesan",
        "syllabus", "syllbus", "sylabuss", "datesheet", "exam", "exams",
        "subject", "subjects", "result",
    }
)

ADMISSION_CONTEXT_CUES = frozenset(
    {
        "admission", "admissions", "counselling", "counseling",
        "dakhla", "daakhla", "edmission", "ਦਾਖਲਾ", "ਦਾਖਲੇ", "ਦਾਖ਼ਲਾ", "ਐਡਮਿਸ਼ਨ",
    }
)

OPEN_STATUS_CUES = frozenset({"open", "2027", "next", "kadon", "ਕਦੋਂ", "ਸ਼ੁਰੂ"})

ROMAN_PUNJABI_MARKERS = {
    "kinni", "kini", "kinne", "kitni", "kiven", "kive", "hunda", "hunde", "chahidi", "chahida",
    "dakhla", "daakhla", "pind", "pendu", "hazri", "haazri", "daso", "dasso",
    "batao", "layi", "lai", "vich", "vichon", "nu", "da", "di", "de", "te", "naal", "si", "hai",
    "han", "ki", "baare", "kehde", "kehdi", "kehda", "kehra", "kihde", "kaun", "kithon", "kithe",
    "padhaunda", "padhaunde", "padhaundi", "parhaunda", "tusi", "saade", "sanu",
    "parhai", "naukri", "wazifa", "kiraya", "kharcha", "chautha", "purana",
    "hethan", "ditti", "gayi", "sabhi", "sari", "rakam", "vargi", "shreni",
    "kadon", "kado", "honge", "hoga", "kehriyan", "ne", "shuru",
}

# Basic Gurmukhi-to-Latin fallback transliteration for proper nouns / unrecognized words
GURMUKHI_CONSONANT_MAP = {
    "ਕ": "k", "ਖ": "kh", "ਗ": "g", "ਘ": "gh", "ਙ": "ng",
    "ਚ": "ch", "ਛ": "chh", "ਜ": "j", "ਝ": "jh", "ਞ": "ny",
    "ਟ": "t", "ਠ": "th", "ਡ": "d", "ਢ": "dh", "ਣ": "n",
    "ਤ": "t", "ਥ": "th", "ਦ": "d", "ਧ": "dh", "ਨ": "n",
    "ਪ": "p", "ਫ": "ph", "ਬ": "b", "ਭ": "bh", "ਮ": "m",
    "ਯ": "y", "ਰ": "r", "ਲ": "l", "ਵ": "v", "ੜ": "r",
    "ਸ਼": "sh", "ਸ": "s", "ਹ": "h",
    "ਖ਼": "kh", "ਗ਼": "g", "ਜ਼": "z", "ਫ਼": "f", "ਲ਼": "l",
}
GURMUKHI_VOWEL_MAP = {
    "ਅ": "a", "ਆ": "aa", "ਇ": "i", "ਈ": "ee", "ਉ": "u", "ਊ": "oo",
    "ਏ": "e", "ਐ": "ai", "ਓ": "o", "ਔ": "au", "ੲ": "i", "ੳ": "u",
    "ਾ": "a", "ਿ": "i", "ੀ": "ee", "ੁ": "u", "ੂ": "oo",
    "ੇ": "e", "ੈ": "ai", "ੋ": "o", "ੌ": "au",
    "ੰ": "n", "ਂ": "n", "ੱ": "", "੍": "", "਼": "",
}


GURMUKHI_STOPWORDS = frozenset(
    {
        "ਵਿੱਚ", "ਵਿਚ", "ਕੌਣ", "ਹੈ", "ਹਨ", "ਦੇ", "ਦਾ", "ਦੀ", "ਦੀਆਂ", "ਦਿਆਂ",
        "ਨੂੰ", "ਤੋਂ", "ਤੇ", "ਅਤੇ", "ਨੇ", "ਕੀ", "ਕਿਹੜਾ", "ਕਿਹੜੀ", "ਕਿਹੜੇ",
        "ਕਿੱਥੋਂ", "ਕਿੱਥੇ", "ਕਿਸ", "ਇਸ", "ਉਸ", "ਬਾਰੇ", "ਲਈ",
        "ਹੋ", "ਗਏ", "ਗਈ", "ਰਹੇ", "ਸੀ", "ਹੋਣਗੇ", "ਹੋਵੇਗਾ",
        "ਰਾਹੀਂ", "ਦੁਆਰਾ", "ਲੈਣ", "ਲੈਣਾ", "ਲੈਣੀ", "ਲਈਏ", "ਲਿਆ",
        "ਸਕੀਏ", "ਸਕਦੇ", "ਸਕਦਾ", "ਸਕਦੀ", "ਹੈਗਾ", "ਹੈਗੀ", "ਹੈਗੇ", "ਸੀਗਾ",
        "ਬਾਅਦ", "ਨਾਲ", "ਕੋਲ", "ਕੋਈ", "ਹੋਵੇ", "ਜਾਵੇ", "ਦੱਸੋ", "ਦੱਸ",
        "ਕਿਰਪਾ", "ਕਰਕੇ", "ਕੀਤਾ", "ਕਰਨਾ", "ਕਰਨੀ", "ਹੁੰਦਾ", "ਹੁੰਦੀ", "ਹੁੰਦੇ",
        "ਵਾਸਤੇ", "ਕਿਵੇਂ", "ਬਣਦਾ", "ਬਣਦੀ", "ਬਣਦੇ",
    }
)


def transliterate_gurmukhi_word(word: str) -> str:
    """Lightweight deterministic phonetic transliteration of a Gurmukhi token to Latin."""
    out: list[str] = []
    idx = 0
    while idx < len(word):
        pair = word[idx : idx + 2]
        if len(pair) == 2 and pair in GURMUKHI_CONSONANT_MAP:
            out.append(GURMUKHI_CONSONANT_MAP[pair])
            if idx + 2 < len(word) and word[idx + 2] in GURMUKHI_CONSONANT_MAP:
                out.append("a")
            idx += 2
            continue
        ch = word[idx]
        if ch in GURMUKHI_CONSONANT_MAP:
            out.append(GURMUKHI_CONSONANT_MAP[ch])
            # Implicit short 'a' if next char is another consonant
            if idx + 1 < len(word) and word[idx + 1] in GURMUKHI_CONSONANT_MAP:
                out.append("a")
        elif ch in GURMUKHI_VOWEL_MAP:
            out.append(GURMUKHI_VOWEL_MAP[ch])
        else:
            out.append(ch.translate(GURMUKHI_DIGIT_MAP))
        idx += 1
    return "".join(out)


def _schwa_collapsed_variants(translit: str) -> list[str]:
    """Emit safe medial-schwa-collapsed and Indian-name spelling variants."""
    if not translit:
        return []
    variants: list[str] = []
    if len(translit) == 3 and translit.endswith(("an", "il")):
        variants.append(translit + translit[-1])
    if len(translit) >= 6:
        collapsed = re.sub(
            r"([bcdfghjklmnpqrstvwxyz])a([bcdfghjklmnpqrstvwxyz]{2})",
            r"\1\2",
            translit,
        )
        if collapsed != translit:
            variants.append(collapsed)
        inder_collapsed = re.sub(
            r"([bcdfghjklmnpqrstvwxyz])a([vw]?ind(?:ar|er))$",
            r"\1\2",
            translit,
        )
        if inder_collapsed != translit and inder_collapsed not in variants:
            variants.append(inder_collapsed)
        for v in list([translit] + variants):
            if v.endswith("indar"):
                inder_v = v[:-5] + "inder"
                if inder_v not in variants:
                    variants.append(inder_v)
    return variants


DEVANAGARI_CONSONANT_MAP = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "फ़": "f", "ड़": "r", "ढ़": "rh",
}
DEVANAGARI_VOWEL_MAP = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ँ": "n", "्": "", "़": "",
}
DEVANAGARI_STOPWORDS = frozenset(
    {
        "में", "कौन", "है", "हैं", "के", "का", "की", "को", "से", "पर",
        "और", "क्या", "किस", "कहाँ", "कहां", "कैसे", "कब", "लिए",
        "थ्रू", "द्वारा", "बाद", "लिया", "लेना", "लेने", "बताओ", "बताइए",
        "चाहिए", "मिलेगा", "मिलता", "मिलती", "सकते", "सकता", "सकती",
        "जाता", "जाती", "होता", "होती", "होते", "करना", "करें", "कृपया", "हेतु",
    }
)

_MULTIWORD_INDIC_MAP: dict[str, tuple[str, ...]] = {
    "ਭੌਤਿਕ ਵਿਗਿਆਨ": ("physics",),
    "भौतिक विज्ञान": ("physics",),
    "ਬੀ ਟੈਕ": ("btech", "b", "tech"),
    "ਬੀ.ਟੈਕ": ("btech", "b", "tech"),
    "ਬੀ. ਟੈਕ": ("btech", "b", "tech"),
    "ਬੀ-ਟੈਕ": ("btech", "b", "tech"),
    "ਐਮ ਟੈਕ": ("mtech", "m", "tech"),
    "ਐਮ.ਟੈਕ": ("mtech", "m", "tech"),
    "ਬੀ ਕਾਮ": ("bcom", "b", "com"),
    "ਬੀ.ਕਾਮ": ("bcom", "b", "com"),
    "ਬੀ ਐਸ ਸੀ": ("bsc",),
    "ਬੀ.ਐਸ.ਸੀ": ("bsc",),
    "ਬੀ ਬੀ ਏ": ("bba",),
    "ਬੀ ਸੀ ਏ": ("bca",),
    "ਜੇ ਈ ਈ": ("jee", "main"),
    "ਲੇਟਰਲ ਐਂਟਰੀ": ("leet", "lateral", "entry"),
    "ਪੋਸਟ ਮੈਟ੍ਰਿਕ": ("post", "matric", "pms"),
    "ਬੱਸ ਪਾਸ": ("bus", "pass", "transport"),
    "बी टेक": ("btech", "b", "tech"),
    "बी.टेक": ("btech", "b", "tech"),
    "एम टेक": ("mtech", "m", "tech"),
    "एम.टेक": ("mtech", "m", "tech"),
    "बी कॉम": ("bcom", "b", "com"),
    "बी एस सी": ("bsc",),
    "लेटरल एंट्री": ("leet", "lateral", "entry"),
    "पोस्ट मैट्रिक": ("post", "matric", "pms"),
    "बस पास": ("bus", "pass", "transport"),
}

_DENSE_DISPLAY_MAP: dict[str, str] = {
    "btech": "B.Tech",
    "mtech": "M.Tech",
    "leet": "LEET",
    "mba": "MBA",
    "mca": "MCA",
    "bca": "BCA",
    "bba": "BBA",
    "bcom": "B.Com",
    "bvoc": "B.Voc",
    "barch": "B.Arch",
    "bsc": "B.Sc",
    "jee": "JEE Main",
    "cmat": "CMAT",
    "ikgptu": "IKGPTU",
    "ptu": "IKGPTU",
    "tfw": "TFW",
    "pms": "PMS",
    "ews": "EWS",
    "nsp": "NSP",
    "sc": "SC",
    "obc": "OBC",
    "cse": "CSE",
    "ece": "ECE",
    "it": "IT",
    "hod": "HOD",
    "gndec": "GNDEC",
    "dr": "Dr.",
}


def transliterate_devanagari_word(word: str) -> str:
    """Lightweight deterministic phonetic transliteration of a Devanagari token to Latin."""
    out: list[str] = []
    idx = 0
    while idx < len(word):
        pair = word[idx : idx + 2]
        if len(pair) == 2 and pair in DEVANAGARI_CONSONANT_MAP:
            out.append(DEVANAGARI_CONSONANT_MAP[pair])
            if idx + 2 < len(word) and word[idx + 2] in DEVANAGARI_CONSONANT_MAP:
                out.append("a")
            idx += 2
            continue
        ch = word[idx]
        if ch in DEVANAGARI_CONSONANT_MAP:
            out.append(DEVANAGARI_CONSONANT_MAP[ch])
            if idx + 1 < len(word) and word[idx + 1] in DEVANAGARI_CONSONANT_MAP:
                out.append("a")
        elif ch in DEVANAGARI_VOWEL_MAP:
            out.append(DEVANAGARI_VOWEL_MAP[ch])
        else:
            out.append(ch)
        idx += 1
    return "".join(out)


def _detect_language_profile(
    query: str,
    ascii_tokens: list[str],
    has_gurmukhi: bool,
    has_devanagari: bool = False,
) -> str:
    has_ascii_alpha = any(any(c.isalpha() for c in t) for t in ascii_tokens)
    roman_hits = sum(1 for t in ascii_tokens if t in ROMAN_PUNJABI_MARKERS)
    if has_gurmukhi and has_ascii_alpha:
        return "mixed_gurmukhi_english"
    if has_gurmukhi:
        return "punjabi_gurmukhi"
    if has_devanagari and has_ascii_alpha:
        return "mixed_hindi_english"
    if has_devanagari:
        return "hindi"
    if roman_hits >= 2 or (roman_hits == 1 and any(t in ROMAN_PUNJABI_LEXICON for t in ascii_tokens)):
        if any(t in {"what", "which", "when", "where", "how", "is", "are", "fees", "admission"} for t in ascii_tokens):
            return "mixed_roman_punjabi_english"
        return "roman_punjabi"
    return "english"


# Common English typos & domain synonyms -> canonical GNDEC search terms for BM25
COMMON_ENGLISH_TYPOS: dict[str, tuple[str, ...]] = {
    "scolarship": ("scholarship", "pms", "post", "matric"),
    "scholarshp": ("scholarship", "pms"),
    "scholership": ("scholarship", "pms"),
    "pricipal": ("principal",),
    "priciple": ("principal",),
    "princpal": ("principal",),
    "vise": ("vice",),
    "addmision": ("admission", "admissions"),
    "admision": ("admission", "admissions"),
    "addmission": ("admission", "admissions"),
    "codinator": ("coordinator",),
    "cordinator": ("coordinator",),
    "coordinater": ("coordinator",),
    "sylabuss": ("syllabus", "syllabi", "scheme"),
    "sylabus": ("syllabus", "syllabi", "scheme"),
    "syllbus": ("syllabus", "syllabi", "scheme"),
    "sallybus": ("syllabus", "syllabi", "scheme"),
    "avaliable": ("available",),
    "avilabe": ("available",),
    "avlable": ("available",),
    "commety": ("committee",),
    "comittee": ("committee",),
    "commitee": ("committee",),
    "alowed": ("allowed",),
    "allwed": ("allowed",),
    "drinking": ("drinking", "alcohol", "liquor", "smoking", "hostel", "rules"),
    "alcohal": ("alcohol", "drinking", "liquor", "hostel", "rules"),
}


def normalize_query_for_retrieval(query: str) -> dict[str, Any]:
    """
    Analyze and expand `query` for BM25 and metadata-aware retrieval while keeping
    `original_query` completely intact.
    """
    original = (query or "").strip()
    ascii_digit_query = original.translate(INDIC_DIGIT_MAP)
    raw_tokens = ALL_TOKEN_RE.findall(ascii_digit_query.lower())
    ascii_tokens = ASCII_WORD_RE.findall(ascii_digit_query.lower())
    has_gurmukhi = bool(GURMUKHI_RE.search(original))
    has_devanagari = bool(DEVANAGARI_RE.search(original))
    lang_profile = _detect_language_profile(original, ascii_tokens, has_gurmukhi, has_devanagari)

    raw_token_set = set(raw_tokens)
    has_semester_context = bool(raw_token_set & SEMESTER_CONTEXT_CUES)
    has_admission_open_context = bool(
        (raw_token_set & ADMISSION_CONTEXT_CUES) and (raw_token_set & OPEN_STATUS_CUES)
    )

    expanded_tokens: list[str] = list(raw_tokens)
    added_expansions: list[str] = []
    mapped_source_tokens: set[str] = set()
    dense_pieces: list[str] = []
    lexicon_hits = 0
    admission_open_expanded = False

    def _add_dense(term: str) -> None:
        clean = _DENSE_DISPLAY_MAP.get(term, term)
        if clean and (not dense_pieces or dense_pieces[-1].lower() != clean.lower()):
            dense_pieces.append(clean)

    consumed_phrase_tokens: set[str] = set()
    for phrase, exps in _MULTIWORD_INDIC_MAP.items():
        if phrase in ascii_digit_query:
            for exp in exps:
                expanded_tokens.append(exp)
                added_expansions.append(exp)
            if exps[0] in ("btech", "mtech", "bcom"):
                _add_dense(exps[0])
            else:
                for exp in exps:
                    _add_dense(exp)
            consumed_phrase_tokens.update(ALL_TOKEN_RE.findall(phrase.lower()))
            lexicon_hits += 1

    for tok in raw_tokens:
        handled_dense = False
        if tok in consumed_phrase_tokens:
            mapped_source_tokens.add(tok)
            continue
        if tok in GURMUKHI_STOPWORDS or tok in DEVANAGARI_STOPWORDS:
            mapped_source_tokens.add(tok)
            continue

        if tok in COMMON_ENGLISH_TYPOS:
            lexicon_hits += 1
            for exp in COMMON_ENGLISH_TYPOS[tok]:
                expanded_tokens.append(exp)
                added_expansions.append(exp)
                _add_dense(exp)

        if tok in GURMUKHI_LEXICON:
            mapped_source_tokens.add(tok)
            lexicon_hits += 1
            for exp in GURMUKHI_LEXICON[tok]:
                expanded_tokens.append(exp)
                added_expansions.append(exp)
            _add_dense(GURMUKHI_LEXICON[tok][0])
            handled_dense = True
        elif GURMUKHI_RE.search(tok):
            # Strip common Gurmukhi inflection suffixes gently for lookup or transliterate
            matched = False
            for base_g, exps in GURMUKHI_LEXICON.items():
                if len(base_g) >= 3 and tok.startswith(base_g):
                    mapped_source_tokens.add(tok)
                    lexicon_hits += 1
                    for exp in exps:
                        expanded_tokens.append(exp)
                        added_expansions.append(exp)
                    _add_dense(exps[0])
                    matched = True
                    handled_dense = True
                    break
            if not matched:
                translit = transliterate_gurmukhi_word(tok)
                if translit:
                    expanded_tokens.append(translit)
                    added_expansions.append(translit)
                    _add_dense(translit)
                    handled_dense = True
                    for variant in _schwa_collapsed_variants(translit):
                        expanded_tokens.append(variant)
                        added_expansions.append(variant)

        if tok in HINDI_LEXICON:
            mapped_source_tokens.add(tok)
            lexicon_hits += 1
            for exp in HINDI_LEXICON[tok]:
                expanded_tokens.append(exp)
                added_expansions.append(exp)
            if not handled_dense:
                _add_dense(HINDI_LEXICON[tok][0])
                handled_dense = True
        elif DEVANAGARI_RE.search(tok):
            matched_h = False
            for base_h, exps in HINDI_LEXICON.items():
                if len(base_h) >= 3 and tok.startswith(base_h):
                    mapped_source_tokens.add(tok)
                    lexicon_hits += 1
                    for exp in exps:
                        expanded_tokens.append(exp)
                        added_expansions.append(exp)
                    if not handled_dense:
                        _add_dense(exps[0])
                        handled_dense = True
                    matched_h = True
                    break
            if not matched_h:
                translit = transliterate_devanagari_word(tok)
                if translit:
                    expanded_tokens.append(translit)
                    added_expansions.append(translit)
                    if not handled_dense:
                        _add_dense(translit)
                        handled_dense = True
                    for variant in _schwa_collapsed_variants(translit):
                        expanded_tokens.append(variant)
                        added_expansions.append(variant)

        if tok in ROMAN_PUNJABI_ORDINAL_BASE:
            ordinal_exps = (
                ROMAN_PUNJABI_LEXICON[tok]
                if has_semester_context
                else ROMAN_PUNJABI_ORDINAL_BASE[tok]
            )
            mapped_source_tokens.add(tok)
            lexicon_hits += 1
            for exp in ordinal_exps:
                expanded_tokens.append(exp)
                added_expansions.append(exp)
            if not handled_dense:
                _add_dense(ordinal_exps[0])
                handled_dense = True
        elif tok in ROMAN_PUNJABI_LEXICON:
            mapped_source_tokens.add(tok)
            lexicon_hits += 1
            for exp in ROMAN_PUNJABI_LEXICON[tok]:
                expanded_tokens.append(exp)
                added_expansions.append(exp)
            if not handled_dense:
                _add_dense(ROMAN_PUNJABI_LEXICON[tok][0])
                handled_dense = True

        if has_admission_open_context and not admission_open_expanded and tok in OPEN_STATUS_CUES:
            for exp in ("counselling", "dates"):
                expanded_tokens.append(exp)
                added_expansions.append(exp)
            admission_open_expanded = True

        english_abbrev = {
            "semester": ("sem",),
            "semesters": ("sem",),
            "tuition": ("fee", "fees", "tfw"),
            "waiver": ("tfw",),
            "programs": ("programmes",),
            "programmes": ("programs",),
        }
        if tok in english_abbrev:
            for exp in english_abbrev[tok]:
                expanded_tokens.append(exp)
                added_expansions.append(exp)

        if not handled_dense:
            if tok not in ROMAN_PUNJABI_MARKERS:
                _add_dense(tok)

    # Build a clean canonical dense-search fallback query ONLY when at least one domain lexicon term matched
    dense_fallback_query = ""
    if (has_gurmukhi or has_devanagari or lang_profile != "english") and lexicon_hits >= 1 and dense_pieces:
        cand = " ".join(dense_pieces).strip()
        if cand and "gndec" not in cand.lower():
            cand = f"GNDEC {cand}"
        if cand.lower() != original.lower():
            dense_fallback_query = cand

    # Deduplicate expansion tail while preserving original terms and ordering cleanly
    seen_tokens = set(raw_tokens)
    deduped_expansions: list[str] = []
    for exp in added_expansions:
        if exp not in seen_tokens:
            seen_tokens.add(exp)
            deduped_expansions.append(exp)
    expanded_tokens = list(raw_tokens) + deduped_expansions
    bm25_query = " ".join(expanded_tokens)
    academic_intent = extract_academic_metadata(title_or_section=bm25_query, text="", url="")

    return {
        "original_query": original,
        "bm25_query": bm25_query,
        "bm25_tokens": expanded_tokens,
        "added_expansions": sorted(set(added_expansions)),
        "mapped_source_tokens": sorted(mapped_source_tokens),
        "dense_fallback_query": dense_fallback_query,
        "language_profile": lang_profile,
        "historical_intent": query_requests_historical(bm25_query),
        "future_intent": query_requests_future(bm25_query),
        "academic_intent": academic_intent,
    }
