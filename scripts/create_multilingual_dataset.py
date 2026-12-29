import json
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "multilingual"
QUESTIONS_PATH = ROOT / "notes" / "multilingual_questions.json"

DOCUMENTS = {
    "multilingual_az_policy.pdf": [
        "Şirkət əməkdaşları həftədə maksimum 3 gün məsafədən işləyə bilərlər.",
        "Komanda üzvlərinin ofisdə iştirakı ilə keçirilən ümumi görüş hər həftənin çərşənbə günü saat 10:00-da başlayır.",
    ],
    "multilingual_az_faq.pdf": [
        "Əməkdaşlar üçün aylıq internet xərci kompensasiyası 75 AZN təşkil edir.",
        "İnternet xərci qəbzi hər ayın 5-dək təqdim edilməlidir. Təsdiqdən sonra ödəniş 7 iş günü ərzində həyata keçirilir.",
    ],
    "multilingual_tr_policy.pdf": [
        "Çalışanlar yılda 24 iş günü ücretli yıllık izin kullanabilir. İzin başvurusu, planlanan başlangıç tarihinden en az 10 gün önce yapılmalıdır.",
        "Esnek çalışma düzeninde ortak çalışma saatleri 10:00 ile 15:00 arasındadır. Çalışanlar mesailerine 08:00 ile 10:00 arasında başlayabilir.",
    ],
    "multilingual_tr_faq.pdf": [
        "İş seyahatlerinde otel konaklaması için gecelik azami ödeme limiti 1800 TRY'dir.",
        "Her çalışanın yıllık eğitim ve gelişim bütçesi 12000 TRY olarak belirlenmiştir.",
    ],
    "multilingual_en_policy.pdf": [
        "All employee account passwords must contain at least 14 characters.",
        "Multi-factor authentication is mandatory for every employee account. Suspected account compromise must be reported within 30 minutes.",
    ],
    "multilingual_en_faq.pdf": [
        "Employees must update their emergency contact information within 48 hours after any change.",
        "Company-provided equipment is eligible for replacement every 36 months.",
    ],
}

QUESTIONS = [
    {
        "question": "Şirkətdə əməkdaşlar həftədə maksimum neçə gün məsafədən işləyə bilərlər?",
        "question_language": "AZ",
        "document_language": "AZ",
        "expected_source": "multilingual_az_policy.pdf",
        "match_text": "maksimum 3 gün məsafədən işləyə bilərlər",
    },
    {
        "question": "İllik məzuniyyət neçə iş günüdür?",
        "question_language": "AZ",
        "document_language": "TR",
        "expected_source": "multilingual_tr_policy.pdf",
        "match_text": "24 iş günü ücretli yıllık izin",
    },
    {
        "question": "İşçilər üçün aylıq internet müavinəti nə qədərdir?",
        "question_language": "AZ",
        "document_language": "AZ",
        "expected_source": "multilingual_az_faq.pdf",
        "match_text": "75 AZN təşkil edir",
    },
    {
        "question": "Şirkət hesabı üçün parol ən azı neçə simvoldan ibarət olmalıdır?",
        "question_language": "AZ",
        "document_language": "EN",
        "expected_source": "multilingual_en_policy.pdf",
        "match_text": "at least 14 characters",
    },
    {
        "question": "Otel xərcləri üçün gecəlik maksimum limit nə qədərdir?",
        "question_language": "AZ",
        "document_language": "TR",
        "expected_source": "multilingual_tr_faq.pdf",
        "match_text": "1800 TRY'dir",
    },
    {
        "question": "Çalışanlar yıllık kaç iş günü ücretli izin kullanabilir?",
        "question_language": "TR",
        "document_language": "TR",
        "expected_source": "multilingual_tr_policy.pdf",
        "match_text": "24 iş günü ücretli yıllık izin",
    },
    {
        "question": "Acil durumda iletişim bilgileri kaç saat içinde güncellenmelidir?",
        "question_language": "TR",
        "document_language": "EN",
        "expected_source": "multilingual_en_faq.pdf",
        "match_text": "within 48 hours",
    },
    {
        "question": "Aylık internet desteği ne kadar?",
        "question_language": "TR",
        "document_language": "AZ",
        "expected_source": "multilingual_az_faq.pdf",
        "match_text": "75 AZN təşkil edir",
    },
    {
        "question": "Ekipman yenileme süresi kaç aydır?",
        "question_language": "TR",
        "document_language": "EN",
        "expected_source": "multilingual_en_faq.pdf",
        "match_text": "every 36 months",
    },
    {
        "question": "Esnek çalışma saatlerinde ortak çalışma saatleri hangileridir?",
        "question_language": "TR",
        "document_language": "TR",
        "expected_source": "multilingual_tr_policy.pdf",
        "match_text": "10:00 ile 15:00 arasındadır",
    },
    {
        "question": "What is the maximum number of remote workdays per week?",
        "question_language": "EN",
        "document_language": "AZ",
        "expected_source": "multilingual_az_policy.pdf",
        "match_text": "maksimum 3 gün məsafədən işləyə bilərlər",
    },
    {
        "question": "What is the annual training allowance?",
        "question_language": "EN",
        "document_language": "TR",
        "expected_source": "multilingual_tr_faq.pdf",
        "match_text": "12000 TRY olarak belirlenmiştir",
    },
    {
        "question": "What is the minimum password length?",
        "question_language": "EN",
        "document_language": "EN",
        "expected_source": "multilingual_en_policy.pdf",
        "match_text": "at least 14 characters",
    },
    {
        "question": "By what date must employees submit the internet allowance receipt?",
        "question_language": "EN",
        "document_language": "AZ",
        "expected_source": "multilingual_az_faq.pdf",
        "match_text": "hər ayın 5-dək təqdim edilməlidir",
    },
    {
        "question": "What is the maximum hotel cost per night?",
        "question_language": "EN",
        "document_language": "TR",
        "expected_source": "multilingual_tr_faq.pdf",
        "match_text": "1800 TRY'dir",
    },
]


def find_font_path() -> Path:
    result = subprocess.run(
        ["fc-match", "-f", "%{file}", "DejaVu Sans"],
        check=True,
        capture_output=True,
        text=True,
    )
    font_path = Path(result.stdout.strip())

    if not font_path.is_file():
        raise FileNotFoundError(f"DejaVu Sans font file was not found: {font_path}")

    return font_path


def create_pdf(filename: str, facts: list[str], font_name: str) -> None:
    output_path = OUTPUT_DIR / filename

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=22 * mm,
        leftMargin=22 * mm,
        topMargin=22 * mm,
        bottomMargin=22 * mm,
        title=filename,
        author="Multilingual RAG Evaluation Dataset",
    )

    styles = getSampleStyleSheet()
    body_style = styles["BodyText"]
    body_style.fontName = font_name
    body_style.fontSize = 11
    body_style.leading = 17

    story = []

    for index, fact in enumerate(facts, start=1):
        paragraph_text = f"{index}. {escape(fact)}"
        story.append(Paragraph(paragraph_text, body_style))
        story.append(Spacer(1, 14))

    document.build(story)
    print(f"Created: {output_path.relative_to(ROOT)}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    QUESTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

    font_path = find_font_path()
    pdfmetrics.registerFont(TTFont("DejaVuSans", str(font_path)))

    for filename, facts in DOCUMENTS.items():
        create_pdf(filename, facts, "DejaVuSans")

    QUESTIONS_PATH.write_text(
        json.dumps(QUESTIONS, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nCreated {len(DOCUMENTS)} PDF documents.")
    print(f"Created {len(QUESTIONS)} evaluation questions.")
    print(f"Questions file: {QUESTIONS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
