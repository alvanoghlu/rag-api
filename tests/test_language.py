from language import (
    detect_language,
    get_abstention_answer,
    get_language_name,
)


def test_detect_azerbaijani():
    question = "İllik məzuniyyət neçə iş günüdür?"

    assert detect_language(question) == "AZ"


def test_detect_turkish():
    question = "Çalışanlar yıllık kaç iş günü ücretli izin kullanabilir?"

    assert detect_language(question) == "TR"


def test_detect_english():
    question = "What is the minimum password length?"

    assert detect_language(question) == "EN"


def test_detect_empty_text_defaults_to_english():
    assert detect_language("") == "EN"
    assert detect_language("   ") == "EN"


def test_language_names():
    assert get_language_name("AZ") == "Azerbaijani"
    assert get_language_name("TR") == "Turkish"
    assert get_language_name("EN") == "English"


def test_localized_abstention_answers():
    assert get_abstention_answer("AZ") == "Bilmirəm."
    assert get_abstention_answer("TR") == "Bilmiyorum."
    assert get_abstention_answer("EN") == "I don't know."
