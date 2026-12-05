# Bulletin integration

The code that lets Bulletin's backend use a local model for answer generation. It follows
Bulletin's rule that every model call goes through the provider layer
(`backend/app/providers/base.py`).

| File | Purpose |
|---|---|
| `bulletin/backend/app/providers/openai_compat.py` | One streaming parser for the OpenAI wire format, shared by llama-server and the hosted API, so time-to-first-token is measured the same way for every model; thinking text is kept out of the answer |
| `bulletin/backend/app/providers/terminus.py` | `TerminusProvider`: answer generation on the local server; embeddings, page reads and attachment extraction delegated to the hosted provider (the model is text-only and the index uses bge-m3). Reasoning text never leaks into the answer |
| `bulletin/backend/app/providers/routing.py` | `RoutingProvider`: lets the app's model picker send one answer to a local variant (`terminus:q8`, `terminus:q4`) while everything else stays on the hosted provider; falls back to the hosted chain if the local server fails before producing text |
| `bulletin/backend/app/providers/factory.py` | Picks the provider from configuration |
| `bulletin/backend/tests/test_terminus_provider.py`, `test_routing_provider.py` | Unit tests (mock transport, no network) |
| `bulletin-backend.patch` | The complete backend diff, including the smaller edits to `config.py`, `base.py`, `openrouter.py` and `main.py` |

The patch was made against the Bulletin backend as of 5 December 2026 and may need small
adjustments on later versions.

## Configuration

```env
# Whole backend on one local model:
BULLETIN_LLM_PROVIDER=terminus
BULLETIN_TERMINUS_BASE_URL=http://127.0.0.1:8080/v1

# Or: keep the hosted models and add local variants to the picker
BULLETIN_TERMINUS_VARIANT_URLS={"q8":"http://127.0.0.1:8080/v1","q4":"http://127.0.0.1:8081/v1"}
# ...and add {"key":"terminus-q8","id":"terminus:q8","name":"Terminus 1 Q8","maker":"Compact Intelligence"}
# to BULLETIN_GENERATION_MODEL_CHOICES.
```

The default (`BULLETIN_LLM_PROVIDER=openrouter`, no variant URLs) builds the hosted provider exactly
as before.
