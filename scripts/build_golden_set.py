import json
import re
import shutil
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

GOLDEN_PATH = Path("eval/golden.json")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
NEAR_DUPLICATE_THRESHOLD = 0.95

TEST_IDS = {
    "AZ01",
    "AZ09",
    "TR01",
    "TR10",
    "EN02",
    "EN10",
    "Q31",
    "Q32",
    "Q33",
    "Q34",
    "Q35",
    "Q36",
    "Q41",
    "Q44",
    "Q47",
    "Q48",
    "Q51",
    "Q52",
    "Q61",
    "Q64",
}


def make_item(
    item_id,
    question,
    language,
    question_type,
    sources=None,
    pages=None,
    answer=None,
    evidence=None,
):
    return {
        "id": item_id,
        "question": question,
        "language": language,
        "type": question_type,
        "split": "train",
        "expected_source": sources,
        "expected_page": pages,
        "reference_answer": answer,
        "expected_evidence": evidence,
    }


def normalize_question(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def get_sources(item):
    value = item["expected_source"]
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return value


def validate_item(item):
    required = {
        "id",
        "question",
        "language",
        "type",
        "split",
        "expected_source",
        "expected_page",
        "reference_answer",
        "expected_evidence",
    }

    missing = required - item.keys()
    if missing:
        raise ValueError(
            f"{item.get('id', 'UNKNOWN')}: missing fields {sorted(missing)}"
        )

    if item["language"] not in {"AZ", "TR", "EN"}:
        raise ValueError(f"{item['id']}: invalid language")

    if item["type"] not in {
        "simple",
        "multi_doc",
        "numeric",
        "multilingual",
        "unanswerable",
    }:
        raise ValueError(f"{item['id']}: invalid type")

    if item["split"] not in {"train", "test"}:
        raise ValueError(f"{item['id']}: invalid split")

    if not isinstance(item["question"], str) or len(item["question"].strip()) < 5:
        raise ValueError(f"{item['id']}: invalid question")

    sources = get_sources(item)
    pages = item["expected_page"]

    if not sources:
        if item["type"] != "unanswerable":
            raise ValueError(f"{item['id']}: only unanswerable can have no source")
        if pages is not None:
            raise ValueError(f"{item['id']}: unanswerable question has pages")
        if item["reference_answer"] is not None:
            raise ValueError(f"{item['id']}: unanswerable question has an answer")
        if item["expected_evidence"] is not None:
            raise ValueError(f"{item['id']}: unanswerable question has evidence")
        return

    if item["type"] == "unanswerable":
        raise ValueError(f"{item['id']}: answerable question marked unanswerable")

    if len(set(sources)) != len(sources):
        raise ValueError(f"{item['id']}: duplicate expected_source entries")

    if item["type"] == "multi_doc" and len(sources) < 2:
        raise ValueError(f"{item['id']}: multi_doc requires at least two sources")

    if item["type"] != "multi_doc" and len(sources) > 1:
        raise ValueError(f"{item['id']}: multiple sources require multi_doc type")

    if isinstance(pages, int):
        pages = [pages]

    if not isinstance(pages, list) or len(pages) != len(sources):
        raise ValueError(f"{item['id']}: expected_page does not match sources")

    if any(not isinstance(page, int) or page < 1 for page in pages):
        raise ValueError(f"{item['id']}: invalid page number")

    if not item["reference_answer"]:
        raise ValueError(f"{item['id']}: missing reference_answer")

    if not item["expected_evidence"]:
        raise ValueError(f"{item['id']}: missing expected_evidence")


def repair_existing_questions(items):
    by_id = {item["id"]: item for item in items}

    repairs = {
        "Q31": make_item(
            "Q31",
            "İllik məzuniyyət neçə iş günüdür və müraciət ən azı neçə iş günü əvvəl edilməlidir?",
            "AZ",
            "multi_doc",
            ["company_policy.pdf", "employee_handbook.pdf"],
            [1, 1],
            "Employees receive 20 working days of annual leave and should submit requests at least 10 working days in advance.",
            ["20 working days", "at least 10 working days in advance"],
        ),
        "Q32": make_item(
            "Q32",
            "Kaybolan şirket cihazı için kime hemen bildirim yapılmalı ve işten ayrılırken şirket varlıklarına ne yapılmalıdır?",
            "TR",
            "multi_doc",
            ["company_policy.pdf", "employee_handbook.pdf"],
            [1, 3],
            "A lost device must be reported to IT immediately. Company property must be returned when employment ends.",
            ["report lost devices to IT immediately", "return all company property"],
        ),
        "Q33": make_item(
            "Q33",
            "How often must privileged access be reviewed, and how often are employee performance reviews conducted?",
            "EN",
            "multi_doc",
            ["security_policy.pdf", "employee_handbook.pdf"],
            [1, 2],
            "Privileged access is reviewed quarterly, while employee performance reviews are conducted twice a year.",
            ["privileged access quarterly", "twice per year"],
        ),
        "Q34": make_item(
            "Q34",
            "Daxili sənədləri portalda necə tapmaq olar və fişinq mesajı aşkar edilərsə nə etmək lazımdır?",
            "AZ",
            "multi_doc",
            ["user_guide.pdf", "security_policy.pdf"],
            [1, 2],
            "Use the Documents tab and search field to find documents. Report phishing through the reporting function or forward it to the security email address.",
            ["Documents tab", "search field", "phishing-report function"],
        ),
        "Q35": make_item(
            "Q35",
            "Çalışanlar haftada kaç gün uzaktan çalışabilir ve başka bir ülkeden çalışmak için ne gerekir?",
            "TR",
            "multi_doc",
            ["company_policy.pdf", "employee_handbook.pdf"],
            [1, 1],
            "Employees may work remotely up to two days per week with manager approval. Working remotely from another country requires prior written approval.",
            ["up to 2 days per week", "prior written approval"],
        ),
        "Q36": make_item(
            "Q36",
            "What must be arranged before confidential information is shared with a vendor, and where must company documents be stored?",
            "EN",
            "multi_doc",
            ["security_policy.pdf", "company_policy.pdf"],
            [3, 1],
            "Sharing confidential information with a vendor requires an appropriate agreement and risk review. Company documents must be stored in approved company systems.",
            [
                "appropriate agreement",
                "required risk review",
                "approved company systems",
            ],
        ),
        "Q37": make_item(
            "Q37",
            "Şifresini unutan əməkdaş parolu necə yeniləyə bilər və performans qiymətləndirməsi ildə neçə dəfə keçirilir?",
            "AZ",
            "multi_doc",
            ["faq.pdf", "employee_handbook.pdf"],
            [1, 2],
            "Employees can reset their password through the company sign-in page using Forgot password and verification. Performance reviews are conducted twice a year.",
            ["Forgot password", "verification", "twice per year"],
        ),
        "Q38": make_item(
            "Q38",
            "Parol paylaşımı konusunda kural nedir ve çalışan kendi başlatmadığı bir MFA isteği aldığında ne yapmalıdır?",
            "TR",
            "multi_doc",
            ["security_policy.pdf", "multilingual_en_policy.pdf"],
            [1, 1],
            "Passwords must never be shared. MFA is mandatory for employee accounts.",
            ["never share passwords", "MFA mandatory"],
        ),
        "Q39": make_item(
            "Q39",
            "How should an employee submit a support request, and where must company documents be stored?",
            "EN",
            "multi_doc",
            ["user_guide.pdf", "company_policy.pdf"],
            [1, 1],
            "Submit a request through Help Desk by selecting New Request and providing the issue details. Company documents must be stored in approved company systems.",
            ["Help Desk", "New Request", "approved company systems"],
        ),
        "Q40": make_item(
            "Q40",
            "What must employees return when leaving the company, and what happens to their system access?",
            "EN",
            "multi_doc",
            ["employee_handbook.pdf", "security_policy.pdf"],
            [3, 1],
            "Employees must return company property and transfer business files and responsibilities. Their access must be removed promptly when they leave.",
            [
                "return company property",
                "transfer business files",
                "access removed promptly",
            ],
        ),
        "Q44": make_item(
            "Q44",
            "Şirketin İstanbul ofisinde kaç toplantı odası bulunmaktadır?",
            "TR",
            "unanswerable",
        ),
        "Q45": make_item(
            "Q45",
            "Şirket yeni işe alınan çalışanlara kaç aylık deneme süresi uyguluyor?",
            "TR",
            "unanswerable",
        ),
        "Q51": make_item(
            "Q51",
            "How many days per week can employees work remotely under the Azerbaijani remote-work policy?",
            "EN",
            "multilingual",
            "multilingual_az_policy.pdf",
            1,
            "A maximum of three days per week.",
            ["həftədə maksimum 3 gün"],
        ),
        "Q52": make_item(
            "Q52",
            "Aylık internet gideri için çalışanlara ne kadar ödeme yapılır?",
            "TR",
            "multilingual",
            "multilingual_az_faq.pdf",
            1,
            "Monthly compensation is 75 AZN.",
            ["75 AZN"],
        ),
        "Q53": make_item(
            "Q53",
            "By what date each month must employees submit the receipt for internet expenses?",
            "EN",
            "multilingual",
            "multilingual_az_faq.pdf",
            1,
            "The receipt must be submitted by the 5th of each month.",
            ["ayın 5-dək"],
        ),
        "Q54": make_item(
            "Q54",
            "How many days of annual paid leave are granted under the Turkish policy?",
            "EN",
            "multilingual",
            "multilingual_tr_policy.pdf",
            1,
            "24 working days per year.",
            ["24 iş günü"],
        ),
        "Q55": make_item(
            "Q55",
            "Within what time range may employees start their workday under the Turkish policy?",
            "EN",
            "multilingual",
            "multilingual_tr_policy.pdf",
            1,
            "Employees may start their workday between 08:00 and 10:00.",
            ["08:00–10:00"],
        ),
        "Q56": make_item(
            "Q56",
            "What is the annual training and development budget per employee in the Turkish FAQ?",
            "EN",
            "multilingual",
            "multilingual_tr_faq.pdf",
            1,
            "12,000 TRY per employee.",
            ["12000 TRY"],
        ),
        "Q57": make_item(
            "Q57",
            "Bir çalışan acil durum iletişim bilgilerini değişiklikten sonra ne kadar sürede güncellemelidir?",
            "TR",
            "multilingual",
            "multilingual_en_faq.pdf",
            1,
            "Within 48 hours after the change.",
            ["within 48 hours"],
        ),
        "Q58": make_item(
            "Q58",
            "Azərbaycan dilindəki FAQ sənədinə əsasən aylıq internet kompensasiyası nə qədərdir?",
            "AZ",
            "multilingual",
            "multilingual_az_faq.pdf",
            1,
            "75 AZN per month.",
            ["75 AZN"],
        ),
        "Q59": make_item(
            "Q59",
            "Within how many minutes must a suspected account compromise be reported under the English policy?",
            "EN",
            "multilingual",
            "multilingual_en_policy.pdf",
            1,
            "Within 30 minutes.",
            ["within 30 minutes"],
        ),
        "Q60": make_item(
            "Q60",
            "What is the maximum hotel reimbursement per night in the Turkish travel FAQ?",
            "EN",
            "multilingual",
            "multilingual_tr_faq.pdf",
            1,
            "1800 TRY per night.",
            ["1800 TRY per night"],
        ),
    }

    for item_id, replacement in repairs.items():
        if item_id not in by_id:
            raise ValueError(f"Missing expected existing question: {item_id}")
        by_id[item_id].clear()
        by_id[item_id].update(replacement)

    return items


def create_new_questions():
    return [
        # Multi-document: 4
        make_item(
            "Q71",
            "İllik məzuniyyət hüququ və məzuniyyət müraciətinin əvvəlcədən verilmə müddəti nə qədərdir?",
            "AZ",
            "multi_doc",
            ["company_policy.pdf", "employee_handbook.pdf"],
            [1, 1],
            "Employees receive 20 working days of annual leave and should request it at least 10 working days in advance.",
            ["20 working days", "at least 10 working days"],
        ),
        make_item(
            "Q72",
            "Şirket hesabı için parola en az kaç karakter olmalı ve MFA kullanımı zorunlu mudur?",
            "TR",
            "multi_doc",
            ["multilingual_en_policy.pdf", "security_policy.pdf"],
            [1, 1],
            "Passwords must contain at least 14 characters and MFA is mandatory.",
            ["14 characters", "MFA mandatory"],
        ),
        make_item(
            "Q73",
            "How can an employee locate internal documents and report a phishing message?",
            "EN",
            "multi_doc",
            ["user_guide.pdf", "security_policy.pdf"],
            [1, 2],
            "Use the Documents tab and search field to locate documents. Report phishing through the reporting function or forward it to the security email address.",
            ["Documents tab", "search field", "phishing-report function"],
        ),
        make_item(
            "Q74",
            "Təchizatçıya məxfi məlumat ötürülməzdən əvvəl hansı yoxlamalar aparılmalı və şirkət sənədləri harada saxlanmalıdır?",
            "AZ",
            "multi_doc",
            ["security_policy.pdf", "company_policy.pdf"],
            [3, 1],
            "An appropriate agreement and risk review are required before sharing confidential information with a vendor. Company documents must be stored in approved company systems.",
            ["appropriate agreement", "risk review", "approved company systems"],
        ),
        # Simple: 6
        make_item(
            "Q75",
            "Şirkət hesabları üçün MFA istifadəsi məcburidirmi?",
            "AZ",
            "simple",
            "multilingual_en_policy.pdf",
            1,
            "Bəli, MFA məcburidir.",
            ["MFA mandatory"],
        ),
        make_item(
            "Q76",
            "Dahili belgeleri bulmak için portalda hangi sekme kullanılmalıdır?",
            "TR",
            "simple",
            "user_guide.pdf",
            1,
            "Documents sekmesi ve arama alanı kullanılmalıdır.",
            ["Documents tab", "search field"],
        ),
        make_item(
            "Q77",
            "Əməkdaş profilində bildiriş parametrlərini haradan dəyişə bilər?",
            "AZ",
            "simple",
            "user_guide.pdf",
            1,
            "Profil menyusundakı My Profile bölməsindən.",
            ["profile menu", "My Profile"],
        ),
        make_item(
            "Q78",
            "Haftalık ekip toplantısı hangi gün ve saatte yapılır?",
            "TR",
            "simple",
            "multilingual_az_policy.pdf",
            1,
            "Çarşamba günü saat 10:00'da.",
            ["Wednesday 10:00"],
        ),
        make_item(
            "Q79",
            "How should employees report a phishing email?",
            "EN",
            "simple",
            "security_policy.pdf",
            2,
            "Use the phishing-report function or forward the message to security@sample-company.example.",
            ["phishing-report function", "security@sample-company.example"],
        ),
        make_item(
            "Q80",
            "Əməkdaşlar öz parollarını başqa şəxslərlə paylaşa bilərlərmi?",
            "AZ",
            "simple",
            "security_policy.pdf",
            1,
            "Xeyr. Parollar heç vaxt paylaşılmamalıdır.",
            ["never share passwords"],
        ),
        # Numeric: 8
        make_item(
            "Q81",
            "Komanda həftəlik iclasını saat neçədə keçirir?",
            "AZ",
            "numeric",
            "multilingual_az_policy.pdf",
            1,
            "Hər çərşənbə günü saat 10:00-da.",
            ["Wednesday 10:00"],
        ),
        make_item(
            "Q82",
            "Aylıq internet xərci üçün kompensasiya neçə AZN-dir?",
            "AZ",
            "numeric",
            "multilingual_az_faq.pdf",
            1,
            "75 AZN.",
            ["75 AZN"],
        ),
        make_item(
            "Q83",
            "Əməkhaqqı hər ayın hansı günü ödənilir?",
            "AZ",
            "numeric",
            "employee_handbook.pdf",
            2,
            "Əməkhaqqı hər ayın son iş günü ödənilir.",
            ["last business day of each month"],
        ),
        make_item(
            "Q84",
            "İnternet xərci kompensasiyası təsdiqdən neçə iş günü sonra ödənilir?",
            "AZ",
            "numeric",
            "multilingual_az_faq.pdf",
            1,
            "Təsdiqdən sonra 7 iş günü ərzində.",
            ["7 business days"],
        ),
        make_item(
            "Q85",
            "Şirket çalışanlarına yılda kaç gün ücretli hastalık izni veriyor?",
            "TR",
            "unanswerable",
        ),
        make_item(
            "Q86",
            "Otel konaklaması için gecelik en yüksek geri ödeme tutarı kaç TRY'dir?",
            "TR",
            "numeric",
            "multilingual_tr_faq.pdf",
            1,
            "Gecelik 1800 TRY.",
            ["1800 TRY"],
        ),
        make_item(
            "Q87",
            "Çalışan başına yıllık eğitim bütçesi kaç TRY'dir?",
            "TR",
            "numeric",
            "multilingual_tr_faq.pdf",
            1,
            "Yıllık 12000 TRY.",
            ["12000 TRY"],
        ),
        make_item(
            "Q88",
            "What is the minimum required password length?",
            "EN",
            "numeric",
            "multilingual_en_policy.pdf",
            1,
            "At least 14 characters.",
            ["14 characters"],
        ),
        # Multilingual: 6
        make_item(
            "Q89",
            "İşçi acil durum iletişim bilgilerini değiştirdikdən sonra neçə saat ərzində yeniləməlidir?",
            "AZ",
            "multilingual",
            "multilingual_en_faq.pdf",
            1,
            "48 saat ərzində.",
            ["within 48 hours"],
        ),
        make_item(
            "Q90",
            "Şirkət avadanlığı neçə aydan bir dəyişdirilir?",
            "AZ",
            "multilingual",
            "multilingual_en_faq.pdf",
            1,
            "Hər 36 aydan bir.",
            ["every 36 months"],
        ),
        make_item(
            "Q91",
            "Şüpheli hesap ele geçirilmesi kaç dakika içinde bildirilmelidir?",
            "TR",
            "multilingual",
            "multilingual_en_policy.pdf",
            1,
            "30 dakika içinde.",
            ["within 30 minutes"],
        ),
        make_item(
            "Q92",
            "Çalışan parolası en az kaç karakter uzunluğunda olmalıdır?",
            "TR",
            "multilingual",
            "multilingual_en_policy.pdf",
            1,
            "En az 14 karakter.",
            ["14 characters"],
        ),
        make_item(
            "Q93",
            "According to the Azerbaijani policy, how many days per week is remote work permitted?",
            "EN",
            "multilingual",
            "multilingual_az_policy.pdf",
            1,
            "Up to three days per week.",
            ["maksimum 3 gün"],
        ),
        make_item(
            "Q94",
            "What are the core working hours under the Turkish policy?",
            "EN",
            "multilingual",
            "multilingual_tr_policy.pdf",
            1,
            "10:00 to 15:00.",
            ["10–15"],
        ),
        # Unanswerable: 6
        make_item(
            "Q95",
            "Şirkətin baş direktorunun şəxsi elektron poçt ünvanı nədir?",
            "AZ",
            "unanswerable",
        ),
        make_item(
            "Q96",
            "Şirkətin əməkdaşlar üçün gündəlik yemək büdcəsi neçə AZN-dir?",
            "AZ",
            "unanswerable",
        ),
        make_item(
            "Q97",
            "Şirket çalışanlarına aylık ulaşım desteği olarak kaç TRY ödeniyor?",
            "TR",
            "unanswerable",
        ),
        make_item(
            "Q98",
            "Şirketin çalışanlara verdiği yıllık performans bonusunun kesin tutarı nedir?",
            "TR",
            "unanswerable",
        ),
        make_item(
            "Q99",
            "Yeni çalışanlara verilen dizüstü bilgisayarın marka ve modeli nedir?",
            "TR",
            "unanswerable",
        ),
        make_item(
            "Q100",
            "Şirketin gelecek mali yıl için satış departmanına belirlediği kesin gelir hedefi nedir?",
            "TR",
            "unanswerable",
        ),
    ]


def check_exact_duplicates(items):
    seen = {}
    duplicates = []

    for item in items:
        normalized = normalize_question(item["question"])
        if normalized in seen:
            duplicates.append((seen[normalized], item["id"]))
        else:
            seen[normalized] = item["id"]

    if duplicates:
        lines = "\n".join(f"{left} <-> {right}" for left, right in duplicates)
        raise ValueError(f"Exact duplicate questions found:\n{lines}")


def check_near_duplicates(items):
    print("\nLoading local multilingual embedding model...")
    model = SentenceTransformer(
        MODEL_NAME,
        local_files_only=True,
    )

    questions = [item["question"] for item in items]
    embeddings = model.encode(
        questions,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    similarities = np.matmul(embeddings, embeddings.T)
    near_duplicates = []

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            similarity = float(similarities[i][j])
            if similarity > NEAR_DUPLICATE_THRESHOLD:
                near_duplicates.append(
                    (
                        items[i]["id"],
                        items[j]["id"],
                        round(similarity, 4),
                    )
                )

    if near_duplicates:
        print("\nPotential near-duplicates:")
        for left, right, score in near_duplicates:
            print(f"{left} <-> {right}: cosine={score}")

        raise ValueError(
            "Near-duplicate threshold exceeded. "
            "Review the listed questions before writing golden.json."
        )

    print("Near-duplicate check passed.")


def print_distribution(items):
    language_counts = Counter(item["language"] for item in items)
    type_counts = Counter(item["type"] for item in items)
    split_counts = Counter(item["split"] for item in items)

    print("\nLanguage distribution:")
    for key, value in sorted(language_counts.items()):
        print(f"  {key}: {value}")

    print("\nType distribution:")
    for key, value in sorted(type_counts.items()):
        print(f"  {key}: {value}")

    print("\nSplit distribution:")
    for key, value in sorted(split_counts.items()):
        print(f"  {key}: {value}")

    expected_languages = {"AZ": 33, "TR": 33, "EN": 34}
    expected_types = {
        "simple": 10,
        "multi_doc": 14,
        "numeric": 36,
        "multilingual": 16,
        "unanswerable": 24,
    }
    expected_splits = {"train": 80, "test": 20}

    if dict(language_counts) != expected_languages:
        raise ValueError(f"Unexpected language distribution: {dict(language_counts)}")

    if dict(type_counts) != expected_types:
        raise ValueError(f"Unexpected type distribution: {dict(type_counts)}")

    if dict(split_counts) != expected_splits:
        raise ValueError(f"Unexpected split distribution: {dict(split_counts)}")


def main():
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(f"Not found: {GOLDEN_PATH}")

    original_items = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    original_first_30 = {
        item["id"]: item["question"]
        for item in original_items
        if item["id"]
        in {
            "AZ01",
            "AZ02",
            "AZ03",
            "AZ04",
            "AZ05",
            "AZ06",
            "AZ07",
            "AZ08",
            "AZ09",
            "AZ10",
            "TR01",
            "TR02",
            "TR03",
            "TR04",
            "TR05",
            "TR06",
            "TR07",
            "TR08",
            "TR09",
            "TR10",
            "EN01",
            "EN02",
            "EN03",
            "EN04",
            "EN05",
            "EN06",
            "EN07",
            "EN08",
            "EN09",
            "EN10",
        }
    }

    if len(original_first_30) != 30:
        raise ValueError("Could not find all original 30 questions.")

    # Remove previously generated Q71-Q100 to make the script rerunnable.
    items = [
        item
        for item in original_items
        if not (
            item["id"].startswith("Q")
            and item["id"][1:].isdigit()
            and 71 <= int(item["id"][1:]) <= 100
        )
    ]

    items = repair_existing_questions(items)

    existing_ids = {item["id"] for item in items}
    new_items = create_new_questions()

    for item in new_items:
        if item["id"] in existing_ids:
            raise ValueError(f"Question ID already exists: {item['id']}")

    items.extend(new_items)

    # Assign a deterministic held-out test split.
    for item in items:
        item["split"] = "test" if item["id"] in TEST_IDS else "train"

    if len(items) != 100:
        raise ValueError(f"Expected 100 questions, got {len(items)}")

    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs found.")

    # Confirm the original 30 question texts were not changed.
    current_first_30 = {
        item["id"]: item["question"]
        for item in items
        if item["id"] in original_first_30
    }

    if current_first_30 != original_first_30:
        raise ValueError("One or more original 30 question texts changed.")

    for item in items:
        validate_item(item)

    print("Structural validation passed.")
    check_exact_duplicates(items)
    check_near_duplicates(items)
    print_distribution(items)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = GOLDEN_PATH.with_name(f"golden.json.backup_{timestamp}")

    shutil.copy2(GOLDEN_PATH, backup_path)

    temporary_path = GOLDEN_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(GOLDEN_PATH)

    print(f"\nBackup created: {backup_path}")
    print(f"Updated: {GOLDEN_PATH}")
    print(f"Total questions: {len(items)}")


if __name__ == "__main__":
    main()
