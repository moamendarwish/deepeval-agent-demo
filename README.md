# DeepEval Agentic Testing Demo

A hands-on repo for learning DeepEval by evaluating LangChain agents across
three shapes — a tool-calling agent, a RAG agent, and a multi-turn chatbot —
plus safety evals. The agents all run on **Gemini**; judge models are
deliberately mixed across the eval files (local **Ollama**, **Gemini**, and
default **GPT-4o**) to exercise DeepEval's cross-vendor model support.

---

## Project layout

### Application code (root)

| File | Purpose |
|---|---|
| `agent_plain.py` | Baseline customer-support agent — LangChain `create_agent` + `ChatGoogleGenerativeAI` (Gemini), two tools (`get_order_status`, `get_refund_policy`). No eval code. |
| `agent_instrumented.py` | Same agent, instrumented for DeepEval: `CallbackHandler` wired into `.invoke()`, `@observe`-wrapped entry point, `update_current_trace(output=...)`. Also pulls in one extra tool (`get_shipping_options`) from `mcp_server.py` over stdio via `langchain-mcp-adapters`. |
| `mcp_server.py` | Minimal `FastMCP` server exposing `get_shipping_options`. Launched as a subprocess by `agent_instrumented.py` at import time. |
| `rag_agent.py` | RAG customer-support agent: 9 policy documents embedded with `OpenAIEmbeddings` into an in-memory `InMemoryVectorStore`, one tool (`search_policies`), retrieved chunks forwarded to the trace as `retrieval_context`. |
| `chatbot.py` | Multi-turn chatbot built directly on the OpenAI Python SDK (no LangChain), pointed at **Gemini's OpenAI-compatible endpoint**. Manages its own tool-call loop and message history; `chat()` returns `(reply, history, tools_called)`. Same two tools as `agent_plain.py`. Run directly for an interactive CLI demo. |
| `policies.txt` | Plain-text policy doc used as the source for `Synthesizer.generate_goldens_from_docs(...)` in `evals/test_agent_synthesized.py`. |

### `evals/` — eval & test files

| File | Metrics | Judge model | Notes |
|---|---|---|---|
| `test_TaskCompletion.py` | `TaskCompletionMetric` | Ollama (`llama3.2:1b`) | Single `LLMTestCase` against `agent_instrumented.py`. |
| `test_TracingComponentsTest.py` | `TaskCompletionMetric`, `ToolCorrectnessMetric` | Ollama (`llama3.2:1b`) | Wraps `support_agent` with `@observe` to forward each golden's `expected_tools`/`expected_output` onto the trace. |
| `test_customMetricEvals.py` | `GEval` ("Correctness") | Gemini (`gemini-3.5-flash-lite`) | Needs `expected_output`; same `@observe` trace-forwarding pattern. |
| `test_multipleEvalsTest.py` | `PromptAlignmentMetric`, `StepEfficiencyMetric` | Ollama (`llama3.2:1b`) | Input-only goldens, no `expected_output` needed. |
| `test_chatbot.py` | `TurnRelevancyMetric`, `KnowledgeRetentionMetric`, `ConversationCompletenessMetric` | Ollama (`llama3.2:1b`) | Drives `chatbot.py` live over 4 turns, builds a `ConversationalTestCase`, evaluates with `evaluate()`. |
| `test_agent_synthesized.py` *(as provided)* | `BiasMetric`, `ToxicityMetric`, `PIILeakageMetric` | GPT-4o (default) | Goldens are synthesized from `policies.txt` via `Synthesizer(model="gpt-4o")` instead of hand-written. |
| `test_chatbotCustomMetric.py` *(as provided)* | `ConversationalGEval` ("Correctness") | GPT-4o (default) | Same 4-turn conversation against `chatbot.py`, judged on `ROLE`/`CONTENT`. |
| `test_rag_agent.py` *(as provided)* | `ContextualPrecisionMetric`, `ContextualRecallMetric`, `AnswerRelevancyMetric`, `FaithfulnessMetric` | GPT-4o (default) | Tests `rag_agent.py`; goldens carry `expected_output` for Precision/Recall. |
| `INTRO_WHY_AI_EVALS.md` | — | — | Conceptual primer (what AI evals are, why a judge LLM is needed) — read before the test files. |

Files marked *(as provided)* are the original course material and haven't
been customized yet; every other file in `evals/` is my own edited version
(these override files of the same name that originally shipped with the
course download).

Every file under `evals/` starts with:
```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```
so it can `import` the root-level modules (`agent_instrumented`, `chatbot`,
`rag_agent`) regardless of where it's run from.

---

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file (gitignored) — see `.env.example`:

```
GEMINI_API_KEY=...     # required: all three agents (agent_plain/instrumented, rag_agent, chatbot) run on Gemini
OPENAI_API_KEY=sk-...  # required: OpenAIEmbeddings in rag_agent.py, and the judge for every file marked "as provided" above
CONFIDENT_API_KEY=...  # optional: streams traces to the Confident AI dashboard
```

`ANTHROPIC_API_KEY` in `.env.example` is currently unused — no file imports
`langchain_anthropic` anymore; the agents moved to Gemini.

Files judged by **Ollama** also need a local Ollama server running with the
model pulled:

```bash
ollama pull llama3.2:1b
ollama serve
```

---

## Running

```bash
# Sanity-check an agent on its own
python agent_plain.py
python agent_instrumented.py
python rag_agent.py
python chatbot.py             # interactive — type 'quit' to exit

# Run an eval (from the repo root)
python evals/test_TaskCompletion.py
python evals/test_TracingComponentsTest.py
python evals/test_customMetricEvals.py
python evals/test_multipleEvalsTest.py
python evals/test_chatbot.py
python evals/test_agent_synthesized.py
python evals/test_chatbotCustomMetric.py
python evals/test_rag_agent.py
```

---

## Architecture notes

- **Agent instrumentation pattern** (`agent_instrumented.py`, `rag_agent.py`): a shared `CallbackHandler()` passed via `config={"callbacks": [...]}` on `.invoke()`/`.ainvoke()` captures every LangChain LLM/tool span; the outer function is wrapped in `@observe(...)`; `update_current_trace(...)` explicitly forwards `output`, and per-golden `expected_tools`/`expected_output`/`retrieval_context` where relevant, since DeepEval reads those from the trace, not the golden directly.
- **MCP tool loading**: `agent_instrumented.py` starts `mcp_server.py` as a stdio subprocess at import time via `langchain_mcp_adapters.MultiServerMCPClient` and merges its tool into the agent's toolset. A dedicated event loop (`_get_loop()`) is reused across calls to avoid cross-loop `asyncio` errors when running inside DeepEval's `evals_iterator()`.
- **Chatbot evaluation pattern** (`chatbot.py` / `evals/test_chatbot*.py`): uses `ConversationalTestCase` + `Turn` objects instead of `Golden`; `run`-style loops drive the chatbot live to collect turns, then call `evaluate()` (not `evals_iterator()`), since there's no golden to iterate over.
- **Cross-vendor judges by design**: the hand-customized eval files intentionally spread judge duty across Ollama (free, local), Gemini, and GPT-4o, instead of a single default judge — useful for comparing how different judge LLMs score the same traces.

---

## Known issues

- **Gemini judge + dict-typed metric schemas**: `KnowledgeRetentionMetric`'s internal `Knowledge` schema has a `Dict[str, ...]` field, which pydantic serializes with `additionalProperties`. Gemini's structured-output `response_schema` (a restricted OpenAPI subset) doesn't support that keyword, so pairing `KnowledgeRetentionMetric` with a `GeminiModel` judge fails with `400 INVALID_ARGUMENT`. Not an issue with the current Ollama-judged `evals/test_chatbot.py`, but worth knowing before switching that file's judge back to Gemini.
