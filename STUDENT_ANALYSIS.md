# CS4603 PA4 — Document Analyst (Student Submission)

Muhammad Zakariya · 27100222 · workspace `https://dbc-12b681c6-11a8.cloud.databricks.com`

This document describes how to set up, run, and deploy the Document Analyst so the
results in `pa4.ipynb` are reproducible, and answers every analysis question.

---

## Setup

```bash
uv sync --extra dev            # core + ruff/pytest (add --extra agents for Bonus B)
cp .env.example .env           # then fill in your values
```

`.env` values used for this submission (the workspace has **no `main` catalog** —
everything lives in the `cs4603` catalog):

| Variable | Value |
|---|---|
| `DATABRICKS_HOST` | `https://dbc-12b681c6-11a8.cloud.databricks.com` |
| `DATABRICKS_TOKEN` | .... |
| `DATABRICKS_MODEL` | `databricks-meta-llama-3-3-70b-instruct` |
| `EMBEDDINGS_ENDPOINT` | `databricks-gte-large-en` |
| `UC_CATALOG` / `UC_SCHEMA` | `cs4603` / `default` |
| `VECTOR_SEARCH_ENDPOINT` | `cs4603_rag_endpoint` *(pre-existing STANDARD endpoint, reused — quota-friendly)* |
| `VECTOR_SEARCH_INDEX` | `cs4603.default.zakariya_analyst_index` |
| `SOURCE_TABLE` | `cs4603.default.zakariya_analyst_chunks` |
| `SERVING_ENDPOINT_NAME` | `zakariya-document-analyst` |
| `SECRET_SCOPE` | `cs4603-deploy` |
| `MCP_SERVER_URL` *(Bonus C)* | `https://cs4603-mcp-tools-7474646727822744.aws.databricksapps.com` |
| `MCP_CLIENT_ID` / `MCP_CLIENT_SECRET` *(Bonus C)* | service principal `cs4603-mcp-client` with `CAN_USE` on the app |

Secrets for the serving container (created once):

```bash
databricks secrets create-scope cs4603-deploy
databricks secrets put-secret cs4603-deploy DATABRICKS_TOKEN  --string-value "dapi..."
databricks secrets put-secret cs4603-deploy DATABRICKS_HOST   --string-value "https://dbc-12b681c6-11a8.cloud.databricks.com"
databricks secrets put-secret cs4603-deploy DATABRICKS_MODEL  --string-value "databricks-meta-llama-3-3-70b-instruct"
# Bonus C:
databricks secrets put-secret cs4603-deploy MCP_CLIENT_ID     --string-value "<sp-application-id>"
databricks secrets put-secret cs4603-deploy MCP_CLIENT_SECRET --string-value "<sp-oauth-secret>"
```

Verify the MCP server (Task 0.2): `uv run python tools/mcp_server.py` — all five tools
(`calculate`, `percentage_change`, `growth_rate`, `compare_values`, `unit_convert`)
respond over stdio; `calculate("16.91 * (1.08 ** 3)")` returns `21.3017`.

## Running locally

1. **Ingest the corpus** (Task 0.3) — one command, **no Databricks notebook needed**:

   ```bash
   uv run python rag/ingest.py
   ```

   `rag/ingest.py` runs the PA2 Part 1 pipeline remotely through the SQL Statement
   Execution API on the serverless warehouse: uploads live in
   `/Volumes/cs4603/default/pa4/annual_report.pdf` (put there once via
   `databricks fs cp data/annual_report.pdf dbfs:/Volumes/cs4603/default/pa4/`), then
   `ai_parse_document` → `cs4603.default.zakariya_analyst_parsed` (VARIANT), then
   `ai_prep_search` + `LATERAL variant_explode` → `cs4603.default.zakariya_analyst_chunks`
   (**7 chunks**; columns `chunk_id`, `chunk_to_retrieve`, `chunk_to_embed`, `source`,
   `page`; Change Data Feed enabled; `page` derived from the parser's
   `pages[0].page_id + 1`). Finally it creates the **TRIGGERED Delta Sync index**
   (`primary_key="chunk_id"`, `embedding_source_column="chunk_to_retrieve"`, managed
   embeddings on `databricks-gte-large-en`), waits for `ONLINE`, and runs a similarity-
   search verification. Passing a `spark` session runs the same SQL in a notebook instead.

2. **Build and run the graph** (`pa4.ipynb`, Part 1 cells):

   ```python
   from agent.graph import build_graph
   graph = build_graph()                    # config.py + rag/store.py + MCP tools
   result = graph.invoke({"messages": [{"role": "user",
             "content": "What was the net income in 2023?"}]})
   print(result["messages"][-1].content)
   ```

3. **Test queries actually run** (full traces in `pa4.ipynb`):

   | Query | Answer produced |
   |-------|-----------------|
   | "What was the net income in 2023?" | ¥1,107 billion [source: annual_report.pdf, p.2] |
   | "What is 15% of 2.4 billion?" | 360 million (MCP computed `2.4e9 * 0.15 = 3.6e+08`) |
   | "What was the revenue in 2023, and what would a 10% increase look like?" | ¥16.91T [source: annual_report.pdf, p.2] → ¥18,601 billion (`16910 * 1.10` via MCP) |

4. **Offline smoke test** (also the Bonus A CI target): `uv run pytest -q` — 5 tests,
   fake LLM/retriever/tool, no network. Covers the combined-query end-to-end path,
   plan parsing fallback, and the empty-retrieval → "not found in documents" path.

## Deployment

```bash
uv run python deployment/deploy.py
```

- **Task 2.1** — `deployment/agent_model.py` validates all five required env vars at
  import (so a misconfigured endpoint fails with a named variable in the logs, not a
  generic `DEPLOYMENT_FAILED`), rebuilds the graph, ends with `mlflow.models.set_model`.
- **Task 2.2** — logs with `mlflow.langchain.log_model`, `code_paths=[agent, rag, tools,
  config.py]`, pip requirements pinned to the locally verified versions, an
  `input_example`, and registers `cs4603.default.zakariya_document_analyst` in Unity
  Catalog.
- **Task 2.3** — creates/updates endpoint **`zakariya-document-analyst`** (Small,
  `scale_to_zero_enabled=True`) with secrets passed **only** as
  `{{secrets/cs4603-deploy/...}}` references plus plaintext `VECTOR_SEARCH_*` /
  `EMBEDDINGS_ENDPOINT`, waits for `READY`, prints
  `https://dbc-12b681c6-11a8.cloud.databricks.com/serving-endpoints/zakariya-document-analyst/invocations`.
- **Task 2.4** — raw curl (HTTP 200), Path-A parsing
  (`data[0]["messages"][-1]["content"]`), 3 queries, local-vs-deployed comparison
  (answers **identical** — temperature 0 + the same code path and the same managed index
  on both sides), warm latency 4–9 s per request. Measured true cold start
  (one timed request against the endpoint while scaled to zero): **47.0 s** to
  HTTP 200 with a correct cited answer — vs ~5 s warm.

**Deployment war stories (real failures hit and fixed):**

1. **Windows → Linux `model_code_path`.** MLflow resolves the models-from-code path
   with `Path(...).resolve()`, so logging from Windows bakes
   `C:\...\agent_model.py` into the MLmodel; the Linux container then computes
   `posixpath.basename(...)`, which cannot split backslashes, and dies at
   `mlflow_parse` with a generic `DEPLOYMENT_FAILED`. Diagnosed via
   `GET /api/2.0/serving-endpoints/<name>/events` (the logs API refuses configs that
   never went READY) plus downloading the artifact and reading MLmodel. Fixed in
   `deploy.py::_make_model_code_path_portable()` — wraps `mlflow.models.Model.save`
   to store the bare basename (the loader only ever joins the basename anyway).
2. **MCP stdio under notebook kernels.** `mcp`'s `stdio_client` binds
   `errlog=sys.stderr` at import time and subprocess spawning calls `errlog.fileno()`;
   Jupyter/nbconvert stderr has no file descriptor → `io.UnsupportedOperation: fileno`.
   Fixed in `agent/graph.py::_ensure_stdio_errlog_usable()` (substitute devnull only
   when the stream has no descriptor).

**Bonus A (CI/CD):** `.github/workflows/deploy.yml` on the fork
`github.com/Zakionthehub/cs4603-pa4` — `lint-and-test` (uv + ruff + the offline smoke
test) gates `deploy` (`needs:` + `if: github.ref == 'refs/heads/main' &&
github.event_name != 'pull_request'`), `workflow_dispatch` for manual runs,
`DATABRICKS_HOST`/`DATABRICKS_TOKEN` from GitHub Secrets, final step prints the model
version + endpoint status. Run #1 on `main` went lint → test → deploy green and
deployed model **v6** to the endpoint entirely from the runner; an intra-fork PR
(`docs/student-analysis` → `main`) then demonstrated the lint+test-only path on the
`pull_request` event, and the post-merge push run deployed **v7**, the version
currently served.

**Bonus B (`agents.deploy()`):** `uv run python deployment/deploy_agents.py`.
`agents.deploy()` **rejects** the raw-LangGraph-state schema ("output schema must be
ChatCompletionResponse or StringResponse"), so `deployment/agent_model_chat.py` wraps
the same graph in an `mlflow.pyfunc.ChatAgent` (v2 style), registered as
`cs4603.default.zakariya_document_analyst_chat`. One call provisioned endpoint
`agents_cs4603-default-zakariya_document_analyst_chat` **and** the Review App
(`.../ml/review-v2/304b9173e3514b529842fd3ebfd93073/chat`). Three queries were
submitted through the Review App with ratings and comments; the review app is bound to
the `pa4-document-analyst` experiment (endpoint tag `MONITOR_EXPERIMENT_ID`), where the
feedback appears as trace assessments. Evidence: `docs/review_app_feedback.png` — the
Review App chat with all three answers (retrieval, calculation, combined) marked
**"Feedback saved"**.

**Bonus C (standalone MCP server):** `deployment/mcp_app/app.py` reuses the GIVEN
FastMCP tools over **streamable-http**; deployed as Databricks App
**`cs4603-mcp-tools`** (staged source: `app.py` + `app.yaml` + `tools/` uploaded with
`databricks workspace import-dir`, then `databricks apps create` / `deploy`). App
ingress **rejects PATs**, so a service principal (`cs4603-mcp-client`) with `CAN_USE`
on the app mints a client-credentials OAuth token
(`agent/graph.py::_mint_app_oauth_token`). The serving endpoint's env carries
`MCP_SERVER_URL` + secret-referenced client credentials. Proof in `pa4.ipynb`: calc
works remotely → `databricks apps stop` → the deployed calculation step returns
`error: tool call 'calculate' failed` (endpoint still healthy) → `apps start` →
recovery. Robustness: if the remote listing fails at graph-build time the model falls
back to the bundled stdio server (a network blip must never kill container startup),
and per-call tool failures are captured as failed step results instead of 500s.

**Cost note:** both serving endpoints were deleted and the app stopped after the
outputs in `pa4.ipynb` were captured.

## Design decisions

- **Supervisor decides *what*, code decides *when to stop*.** Loop termination
  (`current_step_index >= len(plan)`) is computed, not delegated to the LLM; the LLM
  only classifies one step at a time (`rag_agent` / `mcp_tools`), with a keyword
  heuristic fallback so an unparseable reply can never stall the graph.
- **`messages` in → `messages` out.** The synthesizer writes the answer to both
  `final_answer` and the `messages` channel (`AIMessage`) — the serving contract reads
  the last message, so this is what makes the endpoint return non-empty completions.
- **One retriever code path.** `rag/store.py::get_retriever()` targets the managed
  Vector Search index, so local runs and the serving container execute identical code —
  the local-vs-deployed comparison came back character-identical.
- **Deterministic math only.** Calculation steps must call exactly one MCP tool; the
  model's own arithmetic is never trusted (the tool's raw output is quoted in
  `step_results`).
- **Fail loudly at import, degrade gracefully at runtime.** Missing env vars raise
  with names at container startup; a downed tool server yields a visible failed step
  and an honest answer, not a crashed request.

---

## Analysis Questions

### Task 1.2 — Planner

1. **What happens when steps depend on each other? How does your architecture handle this?**
   Dependencies are handled through the shared `step_results` accumulator rather than a
   formal DAG. The planner is prompted to phrase dependencies explicitly ("…using the
   revenue found in step 1"), steps execute strictly in order, and every specialist
   receives all prior results: the MCP node's prompt includes "Facts gathered so far"
   and the LLM extracts the numeric inputs from them when forming the tool call. This
   is visible in the combined-query trace: step 2's tool call `16910 * 1.10` uses the
   revenue that step 1 retrieved. During Bonus C testing the planner even produced a
   4-step chain ("using the outcome of step 2 …") that resolved correctly step by step.
   The limitation: dependencies resolve through the LLM reading text, so a garbled
   step-1 result propagates. A production hardening would be typed step outputs
   (structured `{name: value}` results) referenced by key instead of prose.

2. **Would a replanning step after each execution improve or hurt performance?**
   For this use case it would mostly hurt. Queries over one annual report decompose
   cleanly into 1–5 predictable steps; replanning after each step adds one LLM call per
   iteration (roughly doubling latency — our combined query already makes ~6 sequential
   LLM calls in ~8 s) and introduces a failure mode where the plan drifts or oscillates.
   Example: for "revenue in 2023 plus 10% growth", after retrieving revenue a replanner
   gains nothing — the remaining plan ("compute 10% increase") was never in doubt.
   Replanning pays off when a step's outcome genuinely changes what should happen next,
   e.g. "not found in documents" could trigger a reformulated retrieval query instead
   of marching on. A cheap middle ground: replan **only** on step failure, keep the
   static plan on success.

### Task 1.3 — Supervisor

1. **What is the failure mode if the supervisor misroutes? How would you detect and recover?**
   A misroute sends a step to the wrong specialist. Calc-step → `rag_agent`: the vector
   store returns irrelevant chunks and the extractor answers "not found in documents"
   (or worse, extracts an unrelated figure). Retrieval-step → `mcp_tools`: the LLM has
   no document fact to compute with, so it either calls a tool with invented inputs or
   answers in prose — my MCP node records the prose response rather than a tool result,
   which at least keeps it visible. Detection: both failure shapes are *observable in
   `step_results`* — "not found" on a step that names a metric-and-year, or a calc step
   whose result contains no tool output. Recovery options, in increasing cost: (a) the
   synthesizer already reports unverifiable parts honestly instead of papering over
   them; (b) add a validator in the supervisor loop that checks the result shape
   matches the step type and re-routes to the *other* specialist once before moving on;
   (c) full replanning on failure. My implementation also reduces misroute probability
   structurally: the LLM classifies exactly one step with a one-word contract, and a
   deterministic keyword heuristic takes over when the reply is malformed.

2. **Supervisor pattern vs a single ReAct agent with all tools — when is it worth it?**
   A single ReAct agent is simpler and fine when the tool set is small and each query
   needs 1–2 tool calls. The supervisor pattern earns its complexity when: (a) queries
   are *mixed-mode* — our combined queries interleave retrieval and computation, and
   the explicit plan guarantees each phase happens; (b) you need auditable
   intermediate state — `plan` and `step_results` make every trace inspectable and
   gradeable, whereas ReAct reasoning lives in free-form scratchpad text; (c) prompts
   need to specialize — the RAG extractor and the tool caller have short, focused
   prompts instead of one prompt juggling retrieval formatting *and* tool schemas
   (with small models like Llama-3.3-70B this measurably reduces tool-call mistakes);
   (d) parts must be tuned or swapped independently (we re-pointed the MCP node at a
   remote server in Bonus C without touching retrieval). For a single-document Q&A bot
   with only a calculator, ReAct would be defensible; the assignment's combined
   analytical queries sit exactly where the supervisor starts winning.

### Task 1.4 — RAG Agent

1. **Retrieving for a decomposed step vs the full user query — effect on quality?**
   Mostly an improvement: the step is a *focused* query. For "What was the revenue in
   2023, and what would a 10% increase look like?", retrieving on the full question
   wastes embedding mass on the growth-math clause, which matches nothing in the
   corpus; the decomposed "LOOK UP revenue for fiscal year 2023" embeds cleanly onto
   the financial-highlights chunk (our traces retrieve it at rank 1). It also prevents
   cross-contamination when two facts live in different sections — each step gets its
   own top-k budget. The risk is *context loss*: a step the planner phrases too
   tersely ("find the figure") drops entity context the full query carried. Mitigation
   is at the planner prompt level — steps must be "specific, self-contained search
   queries naming the metric and fiscal year" — which is exactly what our plans produce.

2. **How to improve a vague step like "find relevant financial data" before retrieval?**
   Query rewriting before the vector call: (a) *contextual expansion* — rewrite the
   step conditioned on the original user question and prior step results, so "find
   relevant financial data" becomes "Meridian Motor net revenue and operating profit
   FY2023" (one cheap LLM call, the PA2 query-transform pattern); (b) *multi-query* —
   generate 2–3 paraphrases, retrieve for each, merge by reciprocal-rank fusion, which
   Databricks Vector Search also supports natively via HYBRID search for
   keyword+semantic coverage; (c) *metadata anchoring* — extract the entities the
   question does contain (company, fiscal year) and append them to the query string.
   Cheapest first: since the planner produced the vagueness, fixing the planner prompt
   (require metric + year in every retrieval step) removes most of the problem at the
   source rather than patching it downstream.

### Task 2.1 — Model Definition

1. **Why does models-from-code require a self-contained file? What breaks with external state?**
   Models-from-code serialises *source*, not a pickled object graph: the serving
   container re-executes `agent_model.py` at startup, so everything it references must
   be reconstructible there — imports must resolve from `code_paths` + installed
   `pip_requirements`, and all configuration must arrive via the environment. Anything
   that exists only on my laptop breaks invisibly: a local pgvector container would
   fail at retrieval time (`connection refused` to a host that doesn't exist), a
   hard-coded `C:\...` path fails at load. I hit the path variant of this in the wild:
   MLflow itself recorded my Windows *absolute path* to `agent_model.py` in the model
   metadata, and the Linux container couldn't resolve it — a failure that existed only
   because state (a filesystem layout) leaked into the artifact. The general rule the
   assignment teaches: the artifact must contain *code + declarations*, and every
   runtime dependency must be a service reachable from the container (which is why the
   managed Vector Search index required zero deployment changes).

2. **Querying a managed index at inference vs baking the corpus into the artifact — tradeoffs?**
   *Freshness:* the index wins — re-ingesting updates answers with no re-deploy; a
   baked corpus is frozen at logging time and needs a new model version per document
   change. *Cold-start size:* the index keeps the artifact tiny (ours is ~38 KB of
   code); an embedded store bloats the image, slowing container builds and scale-from-
   zero. *Latency:* baked-in wins per-request — an in-container store is a local read
   (~ms), while Vector Search adds a network hop (tens of ms) — though in our system
   that's noise against 4–9 s of sequential LLM calls. *Failure modes:* baked-in has
   fewer moving parts at runtime (no index outage, no auth expiry, no egress issues);
   the managed index adds exactly the dependencies we saw bite — env vars must reach
   the container and the service must be up — but fails *visibly* and is shared,
   consistent, and independently scalable across every consumer (local dev, both
   endpoints, CI). For a 7-chunk corpus baking would be trivially easy; the managed
   index is the right call the moment corpora grow or change.

### Task 2.3 — Serving Endpoint

1. **Why pass `DATABRICKS_TOKEN` to the endpoint even though it's already authenticated to serve?**
   The endpoint's built-in identity only covers *serving the model* (pulling the
   artifact, receiving requests). At inference time my code is itself a **client** of
   other Databricks services — `ChatOpenAI` calls the foundation-model endpoint,
   `DatabricksVectorSearch` queries the index — and those outbound calls need
   credentials of a principal authorized for those resources. The container has no
   `.env` and inherits nothing from my laptop, so the token must be injected as an
   environment variable, via a secret-scope reference so it never appears in code,
   config JSON, or the UI. (The `agents.deploy()` path in Bonus B shows the modern
   alternative: the framework provisions its own service principal and injects
   short-lived OAuth automatically — my Part 2 model still read `DATABRICKS_TOKEN`
   explicitly, so I passed it as a secret ref there too.)

2. **What happens to in-flight requests when deploying a new version?**
   Databricks does a blue/green rollout. The update builds a *new* served-entity
   (container image → provision → model load → health) while the old config keeps
   serving; only when the candidate is healthy does traffic cut over, and the old
   entity drains — in-flight requests complete against the version that accepted them
   rather than being killed. We observed both sides of this: during every v2→v3→v4
   update the endpoint stayed `ready=READY` with `config_update=IN_PROGRESS` and kept
   answering, and when a candidate *failed* (the Windows-path bug) the endpoint simply
   stayed on the last good config — a failed deploy never took the service down.

### Task 3.2 — Client

1. **Why is exponential backoff better than fixed-interval retries?**
   Because the two retryable conditions both signal *overload or warm-up*, and the
   right response is to give the service progressively more room. With 429s, N clients
   retrying at a fixed 1 s interval re-synchronise into request waves that keep the
   endpoint saturated (retry storm); exponential backoff (1 s, 2 s, 4 s — ideally with
   jitter) spreads and thins the load so the system can drain. With 503s from
   scale-to-zero, the wait until READY is tens of seconds to minutes: fixed short
   intervals burn requests (and rate-limit budget) polling a container that cannot be
   up yet, while doubling delays naturally match the "try soon, then be patient" shape
   of a cold start. Our notebook demo shows the client recovering across real 503s
   emitted while the endpoint was scaling.

2. **Danger of setting `max_retries` too high in production?**
   Retries are *load multipliers*: with many concurrent users, `max_retries=10` turns
   every request into up to 11, exactly when the service is already failing — the
   fastest route to a self-inflicted DDoS and cascading failure. High exponential
   retry counts also mean enormous tail latency (2^10 s ≈ 17 min) during which callers
   hold connections, threads, and memory; upstream timeouts then fire anyway, so the
   retries were pure waste. And retrying can mask a *permanent* fault (bad deploy,
   revoked token) as "still trying", delaying alerts. Production practice: small per-
   request budgets (2–3), jitter, an overall deadline, and a circuit breaker that
   stops retrying when the failure rate spikes.

3. **When choose `ask_streaming()` over `ask()`? Concrete UX example.**
   Whenever a human is watching text arrive and the answer is long: a chat UI over the
   annual report. An analyst asks "Summarize the FY2023 segment performance and risks";
   the full answer takes ~10 s to generate. With `ask()` the user stares at a spinner
   for 10 s; with `ask_streaming()` the first words render in ~1 s and the answer flows
   — the *perceived* latency drops by an order of magnitude and the user can start
   reading (or abort a wrong-direction answer) immediately. `ask()` is the right choice
   for programmatic consumers — batch jobs, evaluation harnesses, anything that parses
   the complete answer. One honest caveat from this assignment: a models-from-code
   langchain endpoint doesn't implement `predict_stream`, so my client parses SSE when
   offered but falls back to yielding the complete answer as one chunk — the interface
   is stream-ready even where the backend isn't.

### Bonus A — CI/CD

1. **Why deploy only from `main`?**
   `main` is the reviewed, protected source of truth; a push there is the deliberate
   "this is ready" signal. Feature branches are experimental by definition — deploying
   them would ship unreviewed, possibly broken code to the live endpoint, and with
   several branches active, concurrent deploys would race and overwrite each other,
   leaving the endpoint serving whichever branch pushed last (irreproducible: no single
   commit describes production). Gating on `main` gives an audit trail — every
   production version maps to a merge commit — and my workflow enforces it twice:
   `needs: lint-and-test` orders the jobs, and
   `if: github.ref == 'refs/heads/main' && github.event_name != 'pull_request'` makes
   PR/branch runs test-only.

2. **What gate would prevent deploying a worse model?**
   An **evaluation gate** between test and deploy: run the candidate against a held-out
   eval set of question/expected-answer pairs from the annual report (retrieval-only,
   calc-only, combined), score it — `mlflow.evaluate` / `mlflow.genai.evaluate` with
   answer-correctness and groundedness judges, plus hard functional checks like "the
   calc answer contains the tool's exact number" — and compare against the metrics
   logged for the currently served version. Fail the job (so `deploy` never runs) if
   the candidate scores below the incumbent minus a small tolerance, or below an
   absolute floor. Two refinements: pin the judge/eval-set version so scores are
   comparable across runs, and for extra safety deploy to a *staging* endpoint first,
   smoke-test it live (our client's `health_check` + 3 canonical queries), then promote
   the UC version alias to production.

### Bonus B — `databricks-agents` SDK

1. **`agents.deploy()` vs the manual MLflow + SDK approach — control gained/lost?**
   The manual path exposes every knob: endpoint name, workload size, exact
   `environment_vars`, secret-scope wiring, when to wait and what to poll — and
   teaches you precisely what a deployment *is*. Its cost is that you own every
   failure mode (I debugged secret refs, env-var propagation, and READY polling by
   hand). `agents.deploy()` collapses all of that into one call and *adds* things the
   manual path doesn't give you at any price: an auto-provisioned Review App, trace
   monitoring bound to the experiment, and automatic auth provisioning. What you lose
   is schema freedom and configuration surface: it refused my raw-LangGraph-state
   model outright ("output schema must be ChatCompletionResponse or StringResponse"),
   forcing the `ChatAgent` wrapper, and it names/configures the endpoint its own way.
   Rule of thumb: `agents.deploy()` for standard chat agents where the golden path
   fits (and the Review App matters); manual when you need a non-chat schema, custom
   endpoint topology, or to understand what broke.

2. **A concrete feedback loop from Review App ratings?**
   Weekly triage loop: (1) pull all traces with assessments from the monitoring
   experiment (`mlflow.search_traces`), partition into "yes" and "no"; (2) cluster the "no"
   by failing node — my own three ratings already produced actionable signal at each
   level: page citations off-by-one vs the report's printed numbering (ingestion:
   derive `page` from printed page labels, not physical PDF index) and scientific
   notation leaking into prose (synthesizer prompt: "write numbers in plain notation");
   (3) turn every "no" trace into a regression case — question + corrected expected
   answer — appended to the eval set from Bonus A's gate, so the failure class can
   never silently return; (4) fix prompt/retrieval/plan logic, re-log, and let the
   CI evaluation gate compare candidate vs incumbent on the *grown* eval set before
   the new version deploys; (5) positively-rated traces become few-shot exemplars for
   the planner/synthesizer prompts. Human ratings thus compound into an ever-stricter
   automated gate instead of being read once and forgotten.

### Bonus C — Standalone MCP server

1. **What did moving the MCP server out of the container gain, and what new failure modes appeared?**
   Gained: *independent lifecycle* — I redeployed tool code with `databricks apps
   deploy` in seconds, no model re-log, no 15-minute endpoint rollout; *independent
   scaling* — one tool service can serve many agents (both my endpoints point at it)
   and scale on its own; *observability* — the app has its own status, logs, and URL
   you can probe directly; *security* — tools run under their own service principal
   with their own ACL instead of inheriting the model container's identity. New
   failure modes, all observed live: *availability* — stopping the app made deployed
   calculation steps fail (`error: tool call 'calculate' failed`) while the bundled
   variant would have kept working; *auth* — a whole new machinery (app ingress
   rejects PATs; my first endpoint update died because the old artifact sent a PAT
   bearer, and OAuth tokens expire hourly); *network* — every tool call is now an
   HTTPS round trip that can time out; and *startup coupling* — loading remote tool
   schemas at graph-build time meant a network blip could kill container boot, which
   is why I added the stdio fallback at load and per-call error capture at runtime.

2. **How to secure the remote server so only the serving endpoint can call it?**
   What I actually built is the first two layers: Databricks Apps ingress requires
   **OAuth** (anonymous → login redirect, PATs → 401), and I created a dedicated
   service principal (`cs4603-mcp-client`) that is the *only* extra principal granted
   `CAN_USE` on the app; its client-id/secret live in the `cs4603-deploy` secret scope
   and are injected only into the serving endpoint, which mints short-lived
   client-credentials tokens. So "the public internet" cannot call the tools at all,
   and other workspace users can't either unless granted. Hardening beyond that:
   scope the SP to this app only and rotate its secret on a schedule; if the platform
   allows, add network-level restriction (private connectivity / IP ACLs) so the app
   isn't even reachable from outside the workspace's network; log and alert on
   tool-call volume per principal to catch credential leakage; and validate inputs
   server-side (the given server already AST-whitelists `calculate` instead of
   `eval`) so even an authenticated caller can't execute arbitrary code.

3. **When is bundling (Part 1) better, and when is the separate service (Bonus C) worth it?**
   Bundle when the tools are small, stateless, pure functions (exactly these five
   math tools), change at the same cadence as the agent, and have a single consumer —
   you get zero network failure modes, no auth machinery, and atomic versioning
   (model vX always ships the tool code it was tested with). The separate service
   wins when any of these flip: multiple agents/teams share the tools (one
   implementation, one ACL, consistent behaviour); tools need their own release
   cadence (fixing a tool bug shouldn't require re-logging and re-rolling every
   model); tools hold state, secrets, or heavy dependencies that don't belong in
   every model image; or tools need independent scaling and monitoring. The honest
   summary from doing both: for these five functions the stdio bundle is objectively
   the better engineering choice — Bonus C's value is that it exercises the
   production pattern (and its real failure modes: auth, availability, startup
   coupling) on a safely small example.
