import re

LANGUAGE_NAMES = {
    "AZ": "Azerbaijani",
    "TR": "Turkish",
    "EN": "English",
}

AZ_MARKERS = {
    "əməkdaşlar",
    "şirkətdə",
    "həftədə",
    "məsafədən",
    "işləyə",
    "müavinəti",
    "neçə",
    "qədər",
    "üçün",
    "məzuniyyət",
    "gecəlik",
    "xərcləri",
    "olmalıdır",
    "ibarət",
    "simvoldan",
    "təqdim",
    "edilməlidir",
    "hər",
    "ay",
}

TR_MARKERS = {
    "çalışanlar",
    "yıllık",
    "kaç",
    "ücretli",
    "izin",
    "çalışma",
    "saatlerinde",
    "ekipman",
    "yenileme",
    "süresi",
    "destek",
    "ne",
    "kadar",
    "içinde",
    "güncellenmelidir",
    "belirlenmiştir",
    "arasındadır",
}

EN_MARKERS = {
    "what",
    "which",
    "when",
    "where",
    "why",
    "how",
    "maximum",
    "minimum",
    "number",
    "week",
    "annual",
    "allowance",
    "employees",
    "submit",
    "receipt",
    "length",
    "remote",
    "workdays",
    "password",
    "hotel",
    "cost",
    "per",
    "night",
}


def detect_language(text: str) -> str:
    normalized = text.lower().strip()

    if normalized == "bilmirəm.":
        return "AZ"

    if normalized == "bilmiyorum.":
        return "TR"

    if normalized == "i don't know.":
        return "EN"

    if not text or not text.strip():
        return "EN"

    normalized = text.lower()
    words = set(re.findall(r"[a-zA-ZəƏğıİöÖşŞçÇüÜ]+", normalized))

    az_score = len(words & AZ_MARKERS)
    tr_score = len(words & TR_MARKERS)
    en_score = len(words & EN_MARKERS)

    if "ə" in normalized:
        az_score += 3

    scores = {
        "AZ": az_score,
        "TR": tr_score,
        "EN": en_score,
    }

    best_language = max(scores, key=scores.get)
    best_score = scores[best_language]

    if best_score == 0:
        return "EN"

    highest_scores = [
        language for language, score in scores.items() if score == best_score
    ]

    if len(highest_scores) > 1:
        return "EN"

    return best_language


def get_language_name(language_code: str) -> str:
    return LANGUAGE_NAMES.get(language_code, "English")


def get_abstention_answer(language_code: str) -> str:
    answers = {
        "AZ": "Bilmirəm.",
        "TR": "Bilmiyorum.",
        "EN": "I don't know.",
    }

    return answers.get(language_code, answers["EN"])
