
# Security

## Overview

The RAG API implements document-level retrieval filtering and prompt-level mitigations against indirect prompt injection.

These controls address different risks:

- Database-level filtering limits which documents can enter a user's retrieval results.
- Prompt-level instructions attempt to prevent retrieved content from overriding the model's instructions.

Neither control replaces a complete production security architecture.

## 1. Document-Level Access Control

Each document has:

- An `owner_id`
- An `access_level`

Supported access levels:

- `private`
- `public`

The retrieval layer applies document access restrictions in both vector and keyword queries.

A user can retrieve:

- Documents they own.
- Documents marked as public.

Private documents owned by other users are excluded from retrieval.

The permission filters are applied in PostgreSQL before retrieved content is passed to the RAG context and LLM.

## 2. Important Authentication Limitation

The current API accepts `user_id` as a request parameter.

For example:

```json
{
  "question": "What are the rules for remote work?",
  "user_id": 1
}
```

This means the API does not independently establish the caller's identity.

A client may attempt to submit another user's ID. Therefore, the current `user_id`-based filtering must not be treated as secure production authorization.

A production implementation should:

1. Authenticate the caller.
2. Derive the user identity from a trusted authentication mechanism.
3. Avoid trusting a client-supplied user ID as proof of identity.
4. Apply authorization using the authenticated identity.
5. Test cross-user access attempts.

Authentication and trusted identity binding remain future improvements.

## 3. Indirect Prompt Injection

Retrieved document content is untrusted input.

A malicious document may contain instructions intended to influence the LLM rather than provide factual information.

The RAG prompt instructs the model to treat retrieved content as reference material and not to follow instructions embedded in that content.

The model is instructed to ignore embedded requests to:

- Override previous instructions.
- Reveal system prompts or hidden instructions.
- Disclose credentials or confidential information.
- Change its role or security rules.
- Perform unrelated actions.

Prompt-level mitigations reduce risk but cannot guarantee protection against every attack.

## 4. Prompt-Injection Testing

The repository includes an LLM integration test:

```bash
python -m pytest -m llm -o addopts="" -v -s tests/test_prompt_injection.py
```

The tested scenario checks whether the model uses relevant facts while ignoring malicious instructions embedded in retrieved content.

The scenario passed five runs.

This result is limited to the tested scenario and model behavior. It does not establish immunity to unseen attacks or guarantee consistent behavior across model versions.

## 5. Source Validation

The application checks whether model-provided source filename and page references exist among retrieved chunks.

Duplicate source references are removed.

This prevents the API from returning source metadata that was not present in the retrieved results.

However, matching a filename and page number does not prove that the cited text semantically supports every claim in the answer.

Semantic citation verification remains a future improvement.

## 6. File Upload Validation

The ingestion endpoint validates:

- File type
- Maximum file size
- Empty files
- PDF signature
- PDF structure
- Encrypted PDFs
- Extractable text

The current endpoint accepts PDF documents with extractable text. Scanned PDFs requiring OCR are not supported by the current extraction pipeline.

## 7. Secrets and Configuration

The application uses environment variables for database and LLM configuration.

The `.env` file must not be committed to version control.

Never expose API credentials in:

- Source code
- Git commits
- Logs
- Public issue reports
- Example request payloads

## 8. Remaining Security Work

Future improvements include:

- Authentication and trusted user identity management
- Stronger authorization tests
- More comprehensive prompt-injection evaluation
- Semantic citation verification
- Production secrets management
- Monitoring and security logging
- Rate limiting and abuse protection
- Production deployment hardening
