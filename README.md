# Self-Healing RAG

A LangGraph-based RAG pipeline that critiques its own answers for grounding
and retries with a reformulated query before falling back to "I don't know."

## Architecture

```
retrieve -> generate -> critic --grounded--------------> respond -> END
                           |
                           |--ungrounded/insufficient (retries left)--> reformulate_query -> retrieve (loop)
                           |
                           '--ungrounded/insufficient (retries exhausted)--> fallback -> END
```

- `retrieve` — similarity search against a local Chroma vector store
- `generate` — Claude Sonnet answers strictly from retrieved chunks
- `critic` — Claude Haiku, forced into structured output, independently
  checks whether every claim in the answer is actually supported by the chunks
- `reformulate_query` — rewrites the search query based on the critic's
  stated reasoning, then loops back to `retrieve`
- `fallback` — graceful "not enough information" response after retries
  are exhausted, surfacing exactly which claims couldn't be verified
- `respond` — final answer + source citations, once grounded

## Reliability features

Beyond the core loop, this implementation includes:

- **Retry/backoff on transient API failures** (`llm_utils.invoke_with_retry`)
  — rate limits, timeouts, and 5xxs get exponential backoff (up to 4 attempts)
  via `tenacity`. This is separate from the critic's semantic retry loop:
  it's "the network call failed," not "the answer was wrong."
- **Hard LLM call budget** (`max_llm_calls`, default 20) — each critic
  rejection costs 3 calls (generate, critic, reformulate), so `max_retries`
  alone doesn't bound cost the way it looks like it should. If the budget
  would be exceeded, the run stops with a graceful message instead of
  spending indefinitely.
- **Graceful degradation on unhandled errors** — `main.py` catches both
  budget overruns and unexpected exceptions (bad API key, network down)
  and returns a user-facing message instead of crashing.
- **Lightweight local embedding fallback** — uses `fastembed` (ONNX
  runtime) instead of a torch-based model, so running without a Voyage
  API key doesn't pull in a multi-GB dependency.

## Tests

28 unit + integration tests, all passing, no API key required (LLM calls
are mocked):

```bash
pytest tests/ -v
```

- `test_routing.py` — the routing function that decides loop vs. fallback
  vs. respond, including boundary conditions (retry_count at/over the cap,
  max_retries=0)
- `test_nodes.py` — fallback message construction, source citation
  formatting, call-budget enforcement
- `test_generate_and_critic.py` — state transformations in the two nodes
  that call an LLM, with `invoke_with_retry` mocked
- `test_graph_integration.py` — runs the **actual compiled graph** through
  full cycles (first-try success, one retry then success, retries
  exhausted → fallback) with only the LLM/vector-store calls mocked. This
  is what proves the loop itself terminates correctly, not just that each
  node is correct in isolation.

What these tests do NOT cover, because it requires a live API key: whether
the critic's judgment is actually good, whether reformulated queries
actually retrieve better chunks, and end-to-end latency/cost in practice.
That has to be evaluated by running it for real against your own data.

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # then fill in ANTHROPIC_API_KEY at minimum
```

Verify the install without needing your API key yet:

```bash
pytest tests/ -v                  # all 28 should pass — no API calls made
```

## Run

```bash
python ingest.py                  # builds ./chroma_db from data/*.txt (run once)
python main.py "What's the refund window for digital products?"

# or interactively:
python main.py
```

Each run prints every attempt (query used, answer, critic verdict + reasoning)
so you can watch the self-healing loop happen, not just see the final answer.

## Try triggering the loop on purpose

The sample knowledge base (`data/`) has refund, shipping, and warranty policies
that are deliberately close in topic. Good test questions:

- `"Do I get a refund if my expedited shipping fee wasn't worth it?"`
  — not covered anywhere; should hit `insufficient_context` and fall back gracefully.
- `"What's the refund policy?"` — should retrieve cleanly and ground on the first try.
- `"Does the warranty cover a laptop I bought from Amazon?"` — tests whether the
  critic catches the model inferring beyond the reseller clause.

## Known limitations / what's still not covered

- **Never run against a live API key by the author of this scaffold.** All
  28 tests pass with mocked LLM calls, which proves the control flow is
  correct — it does not prove the critic's judgment is well-calibrated in
  practice, or that reformulated queries actually improve retrieval. Run
  it against your own data and watch the `history` trace to tune the
  critic and reformulation prompts.
- **`fastembed` local embedding fallback is untested** in this environment
  (no network access to download the ONNX model here) — the import chain
  resolves, but the actual embedding path hasn't produced a real vector.
  Recommend testing `python ingest.py` without a `VOYAGE_API_KEY` early.
- **No persistence beyond a single process run** — `MemorySaver` keeps
  checkpoints in RAM only. Swap for `SqliteSaver` in `graph.py` if you
  want to inspect/resume runs after the process exits.
- **No `NEEDS_HUMAN_REVIEW` path** — genuinely ambiguous cases currently
  fall into the same `fallback` bucket as clean failures. Worth splitting
  if you productionize this.

## Extending this project

- Swap `MemorySaver` for `SqliteSaver` in `graph.py` to persist state across restarts
- Add a `NEEDS_HUMAN_REVIEW` verdict + node for genuinely ambiguous cases
- Log every `state["history"]` to a file — that log is exactly the golden
  dataset input format for an eval pipeline (see the companion project idea:
  "LLM Eval CI/CD Pipeline")
