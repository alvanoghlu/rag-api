# Hybrid Retrieval Error Analysis

## Evaluation Scope

- Golden Set: 30 questions.
- Answerable questions: 25.
- Unanswerable questions: 5.
- Retrieval method: Hybrid Search.
- Inspection depth: Top-10 results.
- Expected source and exact answer chunk are evaluated separately.

## Case 1: AZ06 — Password Length

**Question:** Şirkət hesablarının parolu minimum neçə simvoldan ibarət olmalıdır?

- Expected source: `multilingual_en_policy.pdf`
- Expected page: 1
- Expected answer: At least 14 characters.
- Expected source rank: 4
- Exact answer chunk rank: 5
- Vector exact answer chunk rank: 2

**Evidence:** The exact password rule appears in the English policy. Hybrid retrieves an unrelated MFA chunk from the same source before the password rule.

**Root cause:** Cross-lingual ranking.

**Proposed fix:** Evaluate multilingual retrieval and test a reranking stage for Azerbaijani queries against English documents.

**Golden Set:** Correct. No change required.

## Case 2: AZ07 — Emergency Contact Information

**Question:** İşçi fövqəladə əlaqə məlumatlarını neçə saat ərzində yeniləməlidir?

- Expected source: `multilingual_en_faq.pdf`
- Expected page: 1
- Expected answer: Within 48 hours.
- Exact answer chunk rank: 4

**Evidence:** The first three Hybrid results are unrelated Azerbaijani FAQ and policy chunks. The English FAQ contains the correct 48-hour rule at rank 4.

**Root cause:** Cross-lingual ranking.

**Proposed fix:** Improve cross-language query matching and evaluate multilingual reranking.

**Golden Set:** Correct. No change required.

## Case 3: AZ08 — Equipment Replacement

**Question:** Şirkət avadanlığı neçə aydan bir yenisi ilə əvəz edir?

- Expected source: `multilingual_en_faq.pdf`
- Expected page: 1
- Expected answer: Every 36 months.
- Exact answer chunk rank: 3

**Evidence:** Two unrelated Azerbaijani policy and FAQ chunks appear before the English FAQ containing the 36-month replacement rule.

**Root cause:** Cross-lingual ranking.

**Proposed fix:** Test multilingual reranking and evaluate retrieval across language combinations.

**Golden Set:** Correct. No change required.

## Case 4: TR07 — Emergency Contact Information

**Question:** Çalışan, acil durum iletişim bilgilerini değişiklikten sonra kaç saat içinde güncellemelidir?

- Expected source: `multilingual_en_faq.pdf`
- Expected page: 1
- Expected answer: Within 48 hours.
- Exact answer chunk rank: 3

**Evidence:** Two unrelated Azerbaijani policy and FAQ chunks appear before the English FAQ containing the correct emergency-contact rule.

**Root cause:** Cross-lingual ranking.

**Proposed fix:** Evaluate Turkish-to-English retrieval and test multilingual reranking.

**Golden Set:** Correct. No change required.

## Case 5: EN05 — Unexpected MFA Prompt

**Question:** What should employees do when they receive an unexpected MFA prompt they did not initiate?

- Expected source: `security_policy.pdf`
- Expected page: 2
- Expected answer: Deny the request. Repeated unexpected prompts must be reported to IT Security.
- Exact answer chunk rank: 8
- Expected source first appears at rank 1.

**Evidence:** Rank 1 contains an unrelated phishing section from `security_policy.pdf`. The exact MFA instruction appears in another chunk from the same document at rank 8.

**Root cause:** Hybrid ranking and source-level metric limitation.

**Proposed fix:** Evaluate exact relevant chunks rather than treating every chunk from the expected document as a successful retrieval. Investigate why the exact MFA chunk ranks lower in Hybrid than in Vector Search.

**Golden Set:** Correct. No change required.

## Root Cause Summary

| Root cause | Cases | Count |
|---|---|---:|
| Cross-lingual ranking | AZ06, AZ07, AZ08, TR07 | 4 |
| Hybrid ranking / metric limitation | EN05 | 1 |

## Priority for Next Week

1. Improve cross-lingual retrieval for Azerbaijani and Turkish questions.
2. Evaluate a reranking stage using exact relevant chunks.
3. Extend evaluation to chunk-level Recall@k and MRR.
4. Keep source-level metrics as a separate document retrieval measure.
5. Re-run the Golden Set after retrieval changes and compare results.

## Golden Set Review

All five inspected questions have valid expected sources, pages, and reference answers. No Golden Set correction is required based on the inspected evidence.
