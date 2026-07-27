# API Usage Examples

Reusable `curl` commands for the three endpoints exposed by `src/api.py`, against the local stack set up in `docker-compose.yml` (API on `http://127.0.0.1:8099`, token from `resources/application.env`'s `CTX_API_TOKEN`).

All three endpoints take a `stream` query param (default `true`):
- `stream=true` (default): response is SSE (`data: ...` lines), delivered incrementally.
- `stream=false`: server waits for the full result, then returns one consolidated JSON response — same total wait time, just delivered as a single blob. This is the mode to use from Swagger UI's "Try it out" (Swagger doesn't understand SSE and will otherwise just dump the raw `data:`/`: ping` lines as text).

## 1. `/completion` — ask a question, get a generated answer

Retrieves relevant chunks and sends them + your question to the configured chat model. Reuse the same `sid` across a conversation to keep history (bounded by `window_k` in `resources/definition.json`).

```bash
curl --location "http://127.0.0.1:8099/completion?sid=$(uuidgen)" \
  --header 'ctx-api-token: api-test-token-08312' \
  --header 'Content-Type: application/json' \
  --data '{ "user_query": "What are the key points covered in the indexed documents?" }'
```

Non-streaming (`{"answer": "..."}`):
```bash
curl --location "http://127.0.0.1:8099/completion?sid=$(uuidgen)&stream=false" \
  --header 'ctx-api-token: api-test-token-08312' \
  --header 'Content-Type: application/json' \
  --data '{ "user_query": "What are the key points covered in the indexed documents?" }'
```

## 2. `/search` — fast raw retrieval, no LLM generation

Returns matching chunk text directly — use when you want retrieval as a building block for your own logic, without paying for chat-model generation.

```bash
curl --location "http://127.0.0.1:8099/search" \
  --header 'ctx-api-token: api-test-token-08312' \
  --header 'Content-Type: application/json' \
  --data '{ "user_query": "onboarding steps for new customers", "search_kwargs": {"k": 5} }'
```

Return a metadata field instead of the raw text (e.g. which source file each match came from) via `output_column`:

```bash
curl --location "http://127.0.0.1:8099/search" \
  --header 'ctx-api-token: api-test-token-08312' \
  --header 'Content-Type: application/json' \
  --data '{ "user_query": "refund policy", "search_kwargs": {"k": 3}, "output_column": "source" }'
```

Non-streaming (`{"results": ["...", "..."]}`): add `stream=false` to the URL, e.g. `http://127.0.0.1:8099/search?stream=false`.

## 3. `/history` — read back a conversation transcript

Requires the `sid` of a session that already had at least one `/completion` turn. No request body. Streaming mode returns alternating `^~@^HM` (human) / `^~@^AM` (AI) tagged messages.

```bash
curl --location "http://127.0.0.1:8099/history?sid=<the-sid-used-in-a-prior-/completion-call>" \
  --header 'ctx-api-token: api-test-token-08312'
```

Non-streaming (`{"messages": [{"role": "human"|"ai", "content": "..."}, ...]}`):
```bash
curl --location "http://127.0.0.1:8099/history?sid=<the-sid-used-in-a-prior-/completion-call>&stream=false" \
  --header 'ctx-api-token: api-test-token-08312'
```

## Notes

- Swagger UI (interactive, with real request/response schemas): `http://127.0.0.1:8099/docs`
- `/completion` is the slowest of the three — it retrieves context *and* runs a full chat-model generation. `/search` only embeds the query and does a vector lookup, so it's near-instant by comparison.
- `sid` must be a valid UUID (`uuidgen` on macOS/Linux, or `python3 -c "import uuid; print(uuid.uuid4())"`).
- Chat history is in-memory by default and lost on `rag-api` container restarts (see `resources/definition.json`'s `with_history` block).
