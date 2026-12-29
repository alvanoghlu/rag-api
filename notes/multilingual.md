# Multilingual RAG Retrieval Evaluation

## Overall result

- Questions: 15
- Top-5 hits: 15
- Overall Hit@5: 100.0%

## Results by language pair

| Question language | Document language | Questions | Top-5 hits | Hit rate |
|---|---|---:|---:|---:|
| AZ | AZ | 2 | 2 | 100.0% |
| AZ | EN | 1 | 1 | 100.0% |
| AZ | TR | 2 | 2 | 100.0% |
| EN | AZ | 2 | 2 | 100.0% |
| EN | EN | 1 | 1 | 100.0% |
| EN | TR | 2 | 2 | 100.0% |
| TR | AZ | 1 | 1 | 100.0% |
| TR | EN | 2 | 2 | 100.0% |
| TR | TR | 2 | 2 | 100.0% |

## Weakest observed language pair

No weakest language pair was identified: all tested language pairs achieved 100% Hit@5.

Results are based on the current test sample. Pairs with few questions should not be treated as a conclusive language-level benchmark.

## Individual questions

| # | Question language | Target language | Rank | Hit@5 | Question |
|---:|---|---|---:|---|---|
| 1 | AZ | AZ | 1 | Yes | Şirkətdə əməkdaşlar həftədə maksimum neçə gün məsafədən işləyə bilərlər? |
| 2 | AZ | TR | 4 | Yes | İllik məzuniyyət neçə iş günüdür? |
| 3 | AZ | AZ | 2 | Yes | İşçilər üçün aylıq internet müavinəti nə qədərdir? |
| 4 | AZ | EN | 2 | Yes | Şirkət hesabı üçün parol ən azı neçə simvoldan ibarət olmalıdır? |
| 5 | AZ | TR | 1 | Yes | Otel xərcləri üçün gecəlik maksimum limit nə qədərdir? |
| 6 | TR | TR | 1 | Yes | Çalışanlar yıllık kaç iş günü ücretli izin kullanabilir? |
| 7 | TR | EN | 1 | Yes | Acil durumda iletişim bilgileri kaç saat içinde güncellenmelidir? |
| 8 | TR | AZ | 1 | Yes | Aylık internet desteği ne kadar? |
| 9 | TR | EN | 1 | Yes | Ekipman yenileme süresi kaç aydır? |
| 10 | TR | TR | 1 | Yes | Esnek çalışma saatlerinde ortak çalışma saatleri hangileridir? |
| 11 | EN | AZ | 1 | Yes | What is the maximum number of remote workdays per week? |
| 12 | EN | TR | 1 | Yes | What is the annual training allowance? |
| 13 | EN | EN | 1 | Yes | What is the minimum password length? |
| 14 | EN | AZ | 1 | Yes | By what date must employees submit the internet allowance receipt? |
| 15 | EN | TR | 1 | Yes | What is the maximum hotel cost per night? |


cat >> notes/multilingual.md <<'EOF'

## Task 2: Multilingual Answer Language

### Implementation

- Added language detection for Azerbaijani, Turkish, and English.
- Added localized abstention responses.
- Added an explicit question-language field to the LLM user prompt.
- Updated the system prompt with strict answer-language rules.
- Preserved direct quotations in their original source language.
- Added retry handling for temporary Gemini API errors.
- Added a 3-second delay between evaluation questions.

### Prompt Evaluation

| Metric | Prompt v1 | Prompt v2 |
|---|---:|---:|
| Successful requests | 14/15 | 15/15 |
| Correct answer language | 14/14 | 15/15 |
| Wrong-language answers | 0 | 0 |
| Azerbaijani-to-Turkish errors | 0 | 0 |
| Failed API requests | 1 | 0 |

Prompt v2 achieved 100% language accuracy across all 15
successful evaluation questions.

### Language Distribution

| Language | Questions | Correct |
|---|---:|---:|
| Azerbaijani | 5 | 5 |
| Turkish | 5 | 5 |
| English | 5 | 5 |

### Language Checker Reliability

A simple marker-based language detector is useful for basic
evaluation, but it is not fully reliable. Azerbaijani and
Turkish share vocabulary and characters, so short answers
and ambiguous words can cause misclassification.

### Observations

- Language correctness does not guarantee factual correctness.
- Cross-language retrieval can return inconsistent facts.
- Conflicting source documents must be handled explicitly.
- Answers must remain grounded in retrieved context.
EOF
## English Exercise: Cross-Language Retrieval Comparison

The English query achieved the strongest retrieval quality in this experiment.
Its top four results contained relevant remote-work information from English documents.
The Azerbaijani query also retrieved a relevant result at rank one, but the retrieved policy conflicts with the English company policy.
The Turkish query retrieved an Azerbaijani document at rank one, indicating a cross-language retrieval limitation.
These results show that retrieval quality depends on document coverage, language representation, and consistency across the indexed corpus.
