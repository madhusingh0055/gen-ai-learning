# NVIDIA NIM AI Service

Minimal standalone FastAPI service that connects to NVIDIA NIM using its OpenAI-compatible API.

## Project Structure

```text
ai_service/
├── main.py
├── agent.py
├── llm.py
├── memory.py
├── classifier.py
├── schemas.py
├── tools.py
├── tool_registry.py
├── langchain_service/
│   ├── __init__.py
│   ├── model.py
│   ├── prompts.py
│   ├── chains.py
│   ├── runnables.py
│   ├── workflows.py
│   ├── tools.py
│   ├── agent.py
│   ├── middleware.py
│   └── examples.py
├── rag_service/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── similarity.py
│   ├── semantic_search.py
│   ├── vector_store.py
│   ├── indexing.py
│   ├── retriever.py
│   ├── context_builder.py
│   ├── generator.py
│   ├── prompts.py
│   ├── pipeline.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── loaders.py
│   │   ├── cleaner.py
│   │   ├── chunkers.py
│   │   ├── metadata.py
│   │   └── pipeline.py
│   ├── sparse_retrieval/
│   │   ├── __init__.py
│   │   ├── tokenizer.py
│   │   ├── inverted_index.py
│   │   ├── tfidf.py
│   │   ├── bm25.py
│   │   ├── retriever.py
│   │   ├── benchmark.py
│   │   └── examples.py
│   ├── hybrid_retrieval/
│   │   ├── __init__.py
│   │   ├── normalization.py
│   │   ├── fusion.py
│   │   ├── rrf.py
│   │   ├── retriever.py
│   │   ├── evaluator.py
│   │   └── examples.py
│   ├── advanced_retrieval/
│   │   ├── __init__.py
│   │   ├── bi_encoder.py
│   │   ├── cross_encoder.py
│   │   ├── reranker.py
│   │   ├── mmr.py
│   │   ├── deduplication.py
│   │   ├── pipeline.py
│   │   ├── evaluator.py
│   │   └── examples.py
│   ├── query_transformation/
│   │   ├── __init__.py
│   │   ├── prompts.py
│   │   ├── query_rewriter.py
│   │   ├── multi_query.py
│   │   ├── hyde.py
│   │   ├── step_back.py
│   │   ├── decomposition.py
│   │   ├── contextualizer.py
│   │   ├── pipeline.py
│   │   ├── evaluator.py
│   │   └── examples.py
│   ├── advanced_retrieval/
│   │   ├── __init__.py
│   │   ├── bi_encoder.py
│   │   ├── cross_encoder.py
│   │   ├── reranker.py
│   │   ├── mmr.py
│   │   ├── deduplication.py
│   │   ├── pipeline.py
│   │   ├── evaluator.py
│   │   └── examples.py
│   ├── query_transformation/
│   │   ├── __init__.py
│   │   ├── prompts.py
│   │   ├── query_rewriter.py
│   │   ├── multi_query.py
│   │   ├── hyde.py
│   │   ├── step_back.py
│   │   ├── decomposition.py
│   │   ├── contextualizer.py
│   │   ├── pipeline.py
│   │   ├── evaluator.py
│   │   └── examples.py
│   ├── knowledge/
│   │   ├── refund_policy.pdf
│   │   ├── subscription_policy.md
│   │   ├── troubleshooting.txt
│   │   ├── billing_policy.md
│   │   ├── account_policy.md
│   │   └── product_features.md
│   ├── examples.py
│   ├── documents.json
│   └── qdrant_data/  (gitignored local persistent storage)
├── config.py
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Configuration

Edit `.env` and fill in your NVIDIA NIM API key and a supported model ID (do not commit `.env`):

```env
NVIDIA_API_KEY=your_api_key
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=your_supported_model_id
BUSINESS_API_URL=http://127.0.0.1:8000
NVIDIA_EMBEDDING_MODEL=your_supported_embedding_model
NVIDIA_RERANK_MODEL=your_supported_reranking_model
NVIDIA_RERANK_URL=your_supported_reranking_endpoint
```

## Installation

### Linux / macOS

```bash
cd ai_service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
cd ai_service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> Using `python -m pip` and `python -m uvicorn` avoids Windows launcher path issues when folders contain spaces.

## Execution

Test the LLM directly:

```bash
python llm.py
```

Start FastAPI on port `8001`:

```bash
python -m uvicorn main:app --port 8001 --reload
```

Swagger UI: http://127.0.0.1:8001/docs

## Endpoints

- `GET /health` — Returns `{"status": "ok"}`
- `GET /hello` — Calls NVIDIA NIM and returns `{"response": "<actual generated text>"}`
- `POST /chat` — Sends the CloudDesk system prompt, prior session history (latest 10 messages), and current user `message` to NVIDIA NIM (`temperature=0.3`, `max_tokens=512`), stores both turns in memory, and returns `{"session_id": "...", "response": "..."}`
- `GET /sessions/{session_id}/history` — Returns stored conversation history for a session
- `DELETE /sessions/{session_id}` — Clears stored conversation history for a session
- `POST /classify` — Classifies a single customer `message` into validated JSON (`intent`, `sub_intent`, `priority`, `sentiment`, `summary`, `requires_action`) independently of conversation memory (`temperature=0`, retries once on invalid JSON/schema)
- `POST /chat/tools` — Native OpenAI-compatible LLM function calling connected to the Customer Support business backend (`http://127.0.0.1:8000`), single tool-execution round, supports multiple tool calls in one LLM turn
- `POST /chat/agent` — Bounded ReAct-style autonomous investigation agent (`MAX_ITERATIONS=5`, `MAX_TOOL_EXECUTIONS=10`, duplicate call detection, timeouts, optional `include_trace`)
- `POST /langchain/chat` — Customer support chat via LCEL (`customer_support_prompt | ChatNVIDIA | StrOutputParser`)
- `POST /langchain/classify` — Intent classification via LCEL + `PydanticOutputParser` (reusing `ClassificationResult`)
- `POST /langchain/summarize` — Concise complaint summarization via LCEL
- `POST /langchain/batch` — Batch execution over multiple messages via `.batch()`
- `POST /langchain/analyze` — Full complaint analysis workflow (`normalize` → `RunnablePassthrough` → `RunnableParallel` → `RunnableBranch` → specialized reply)
- `POST /langchain/parallel` — Runs classification, sentiment, and summarization concurrently via `RunnableParallel`
- `POST /langchain/route` — Classifies intent and deterministically routes to a specialized chain (`billing`, `refund`, `account`, `technical`, `general`)
- `POST /langchain/benchmark` — Benchmarks actual sequential vs. parallel execution latency
- `POST /langchain/tools` — Demonstrates `ChatNVIDIA.bind_tools()` with manual tool execution and `ToolMessage`
- `POST /langchain/agent` — Runs the modern LangChain `create_agent()` (built on LangGraph internally) with limit, retry, error, and deduplication middleware
- `POST /embeddings` — Generates an embedding via NVIDIA NIM (`NVIDIA_EMBEDDING_MODEL`) and returns dimensions, magnitude, and vector
- `POST /similarity` — Embeds two texts and returns cosine similarity, Euclidean distance, and dot product
- `POST /search/semantic` — Brute-force semantic search over 30 CloudDesk docs (`cosine`, `dot`, or `euclidean`)
- `POST /search/keyword` — Basic word-overlap keyword search over the same 30 docs
- `POST /search/compare` — Side-by-side keyword vs. semantic search results
- `POST /vector/index` — Indexes all CloudDesk documents into persistent local Qdrant (`clouddesk_knowledge`)
- `GET /vector/collections` — Lists Qdrant collections
- `GET /vector/collections/info` — Returns collection config, vector dimension, distance metric, model, and point count
- `POST /vector/search` — Semantic search via Qdrant `query_points()` with optional metadata filters
- `GET /vector/documents/{document_id}` — Retrieves an indexed document from Qdrant
- `DELETE /vector/documents/{document_id}` — Deletes an indexed document from Qdrant
- `POST /vector/compare` — Compares NumPy brute-force vs. Qdrant retrieval (separating embedding time from retrieval time)
- `POST /rag/chat` — Full RAG pipeline (`retrieve` → `threshold` → `build_context` → `generate` → `validate_citations`)
- `POST /rag/retrieve` — Retrieves matching docs without calling the chat model
- `POST /rag/compare` — Compares ungrounded normal LLM answer vs. grounded RAG answer
- `POST /rag/debug` — Returns full observable RAG trace (query, docs, context, prompt, answer, tokens, timings)
- `POST /documents/upload` — Validates & stores uploaded PDF, Markdown, TXT, or JSON documents
- `POST /documents/chunk` — Loads, cleans, and chunks a document with full chunk metadata
- `POST /documents/index` — Chunks and indexes a document into a strategy-specific Qdrant collection (deleting obsolete chunks on reindex)
- `POST /documents/compare-chunking` — Compares chunk count, min/avg/max size, total chars, latency, and sample chunks across strategies
- `POST /rag/compare-chunking` — Runs the same question against multiple chunking-strategy collections
- `POST /search/tfidf` — Sparse TF-IDF cosine retrieval implemented from scratch
- `POST /search/bm25` — Sparse BM25 Okapi retrieval with configurable `k1` and `b`
- `GET /search/vocabulary` — Returns vocabulary size, document count, and avg doc length
- `GET /search/term/{term}` — Returns TF, DF, standard/smoothed/BM25 IDF, and posting list
- `POST /search/compare-all` — Compares keyword, TF-IDF, BM25, and dense Qdrant search side by side
- `POST /search/hybrid` — Hybrid BM25 + dense retrieval (`sparse`, `dense`, `weighted`, `rrf`, `weighted_rrf`) with degraded fallback
- `POST /search/fusion/compare` — Compares BM25, dense, weighted score fusion, RRF, and weighted RRF
- `POST /search/fusion/debug` — Returns raw sparse/dense candidates, normalized scores, fusion breakdown, and latency
- `POST /rag/hybrid` — Full RAG answer generation backed by `HybridRetriever`
- `POST /search/rerank` — Two-stage retrieval: hybrid candidates → NVIDIA NIM cross-encoder reranking (explicit degraded fallback if unconfigured/unavailable)
- `POST /search/mmr` — Hybrid retrieval + Maximal Marginal Relevance diversity selection
- `POST /search/advanced` — Configurable hybrid + dedupe + optional rerank + optional MMR
- `POST /search/rerank/compare` — Compares dense, hybrid, hybrid+rerank, hybrid+MMR, and hybrid+rerank+MMR
- `POST /rag/advanced` — Grounded RAG answer generation backed by `AdvancedRetriever`
- `POST /query/rewrite`, `/query/multi`, `/query/hyde`, `/query/step-back`, `/query/decompose`, `/query/contextualize` — Individual query transformation endpoints
- `POST /search/transformed`, `/rag/transformed`, `/query/compare` — Integrated transformation retrieval, full RAG, and strategy comparison
- `POST /search/rerank` — Two-stage retrieval: hybrid candidates → NVIDIA NIM cross-encoder reranking (explicit degraded fallback if unconfigured/unavailable)
- `POST /search/mmr` — Hybrid retrieval + Maximal Marginal Relevance diversity selection
- `POST /search/advanced` — Configurable hybrid + dedupe + optional rerank + optional MMR
- `POST /search/rerank/compare` — Compares dense, hybrid, hybrid+rerank, hybrid+MMR, and hybrid+rerank+MMR
- `POST /rag/advanced` — Grounded RAG answer generation backed by `AdvancedRetriever`
- `POST /query/rewrite`, `/query/multi`, `/query/hyde`, `/query/step-back`, `/query/decompose`, `/query/contextualize` — Individual query transformation endpoints
- `POST /search/transformed`, `/rag/transformed`, `/query/compare` — Integrated transformation retrieval, full RAG, and strategy comparison

> Conversation memory is stored in an in-memory Python dictionary inside a single worker, so it resets whenever the server restarts.

### Available Read-Only Tools (`tools.py` & `tool_registry.py`)

| Tool Name | Backend Endpoint |
|---|---|
| `get_customer_details` | `GET /customers/{customer_id}` |
| `get_payment_history` | `GET /customers/{customer_id}/payments` |
| `get_payment_details` | `GET /payments/{payment_id}` |
| `get_customer_refunds` | `GET /customers/{customer_id}/refunds` |
| `get_customer_tickets` | `GET /customers/{customer_id}/tickets` |
| `get_refund_details` | `GET /refunds/{refund_id}` |

> **Note:** Start the business backend (`d:\Gen AI\backend`) on port `8000` before calling `POST /chat/tools`. Its sample data uses IDs like `cust_001`–`cust_010` and `pay_001`–`pay_030` (unknown IDs like `C999` cleanly return a `404` error dict to the LLM).

## Native OpenAI SDK vs. LangChain Comparison

| Concept | Native Implementation | LangChain Implementation |
|---|---|---|
| Client / model | `OpenAI(base_url=..., api_key=...)` | `ChatNVIDIA(model=..., api_key=..., base_url=...)` |
| Messages | `{"role": "user", "content": "..."}` dicts | `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage` |
| Prompts | Python f-strings / constants | `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder` |
| Output parsing | `json.loads()` + `ClassificationResult.model_validate()` | `StrOutputParser`, `JsonOutputParser`, `PydanticOutputParser`, `with_structured_output()` |
| Composition | Sequential Python function calls | LCEL pipe operator: `prompt \| llm \| parser` |
| Sync vs. async | Sync `client.post(...)` | `invoke()` (sync) and `ainvoke()` (async) |
| Batching | Manual `for` loop per request | `chain.batch([...])` |
| Streaming | Not implemented | `llm.stream(...)` yielding `AIMessageChunk` |

Run standalone LangChain concept examples:

```bash
python -m langchain_service.examples          # offline concepts
python -m langchain_service.examples --live   # includes live NVIDIA NIM calls
```

### Vector Indexing Fundamentals (KNN, ANN & HNSW)

- **Exact nearest neighbor (KNN):** Compares the query vector to every stored vector (100% recall, `O(N*d)` latency).
- **Approximate nearest neighbor (ANN):** Uses index structures to skip most vectors—trading a tiny drop in recall for dramatic speed gains at large scale.
- **HNSW (Hierarchical Navigable Small World):** A multi-layer proximity graph where upper layers hold long-range jumps and lower layers hold dense local links.
  - `m`: max links per node (higher = better recall, more RAM).
  - `ef_construct`: search depth while building the index (higher = slower build, better graph quality).
  - `ef_search` / `hnsw_ef`: search depth during queries (higher = higher recall, slightly slower queries).
- **Payload indexing:** Indexes metadata fields (like `category`) so filtered searches stay fast.
- **Local-mode limitation:** `QdrantClient(path="./qdrant_data")` persists data locally with no Docker/cloud required, **but uses exact brute-force scans rather than server-side HNSW**. True ANN/HNSW benchmarks require Qdrant server mode.

### Sample `POST /search/hybrid` Request

```bash
curl -X POST "http://127.0.0.1:8001/search/hybrid" \
  -H "Content-Type: application/json" \
  -d '{"query": "PAY-102 money deducted twice", "top_k": 5, "candidate_k": 20, "fusion_method": "rrf", "rrf_k": 60}'
```

Run hybrid fusion & RRF demos:

```bash
python -m rag_service.hybrid_retrieval.examples
```

### Sample `POST /search/bm25` Request

```bash
curl -X POST "http://127.0.0.1:8001/search/bm25" \
  -H "Content-Type: application/json" \
  -d '{"query": "ERR-401 login failure", "top_k": 5, "k1": 1.5, "b": 0.75}'
```

Run all sparse retrieval demos & 20-query evaluation:

```bash
python -m rag_service.sparse_retrieval.examples
```

### Sample `POST /documents/chunk` Request

```bash
curl -X POST "http://127.0.0.1:8001/documents/chunk" \
  -H "Content-Type: application/json" \
  -d '{"document_id": "D001", "strategy": "recursive", "chunk_size": 500, "chunk_overlap": 100}'
```

### Sample `POST /rag/chat` Request

```bash
curl -X POST "http://127.0.0.1:8001/rag/chat" \
  -H "Content-Type: application/json" \
  -d '{"message": "What happens if I am charged twice?", "top_k": 3, "backend": "qdrant"}'
```

*(Pass `"backend": "numpy"` if Qdrant local mode is blocked on Windows by `cygrpc` Application Control policies.)*

### Sample `POST /vector/search` Request

```bash
curl -X POST "http://127.0.0.1:8001/vector/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "I was charged twice.", "top_k": 3, "category": "billing"}'
```

### Sample `POST /search/compare` Request

```bash
curl -X POST "http://127.0.0.1:8001/search/compare" \
  -H "Content-Type: application/json" \
  -d '{"query": "My money was deducted twice.", "top_k": 3, "metric": "cosine"}'
```

Run standalone embedding & similarity demos:

```bash
python -m rag_service.examples          # offline math & edge cases
python -m rag_service.examples --live   # live NVIDIA NIM experiments
```

### Sample `POST /langchain/agent` Request

```bash
curl -X POST "http://127.0.0.1:8001/langchain/agent" \
  -H "Content-Type: application/json" \
  -d '{"message": "Investigate whether cust_001 was charged twice and whether a refund exists."}'
```

### Sample `POST /langchain/analyze` Request

```bash
curl -X POST "http://127.0.0.1:8001/langchain/analyze" \
  -H "Content-Type: application/json" \
  -d '{"message": "I paid for my subscription twice and still cannot access my account."}'
```

### Sample `POST /chat/agent` Request

```bash
curl -X POST "http://127.0.0.1:8001/chat/agent" \
  -H "Content-Type: application/json" \
  -d '{"message": "Investigate whether customer cust_001 was charged twice and whether a refund already exists.", "include_trace": true}'
```

Example response:

```json
{
  "response": "Customer cust_001 has two successful payments for billing period 2026-12 (pay_003 and pay_004). A pending refund (ref_001) already exists for pay_004.",
  "iterations": 4,
  "tools_used": [
    "get_payment_history",
    "get_customer_refunds",
    "get_refund_details"
  ],
  "status": "completed",
  "termination_reason": "final_answer_returned"
}
```

### Sample `POST /chat/tools` Request

```bash
curl -X POST "http://127.0.0.1:8001/chat/tools" \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the subscription plan of cust_001?"}'
```

Example response:

```json
{
  "response": "Customer cust_001 currently has the pro subscription plan.",
  "tools_used": [
    {
      "name": "get_customer_details",
      "arguments": {
        "customer_id": "cust_001"
      }
    }
  ]
}
```

### Supported Classification Values

- **intent:** `account`, `billing`, `refund`, `subscription`, `technical`, `general`, `unknown`
- **priority:** `low`, `normal`, `high`, `critical`
- **sentiment:** `positive`, `neutral`, `negative`

Run all 10 built-in classification test cases directly from the CLI:

```bash
python classifier.py
```

`classifier.py` also includes optional helpers `classify_with_json_mode()` and `classify_with_json_schema()` for models that natively support `response_format`.

### Sample `curl` Requests

```bash
# Classify a customer support message
curl -X POST "http://127.0.0.1:8001/classify" \
  -H "Content-Type: application/json" \
  -d '{"message": "I was charged twice for my subscription."}'

# Expected response shape:
# {
#   "intent": "billing",
#   "sub_intent": "duplicate_payment",
#   "priority": "high",
#   "sentiment": "negative",
#   "summary": "Customer reports a duplicate subscription charge.",
#   "requires_action": true
# }

# Turn 1 (chat with memory)
curl -X POST "http://127.0.0.1:8001/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "session-001", "message": "My name is Rahul."}'

# Turn 2 (same session remembers prior context)
curl -X POST "http://127.0.0.1:8001/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "session-001", "message": "What is my name?"}'

# Inspect history
curl "http://127.0.0.1:8001/sessions/session-001/history"

# Clear session history
curl -X DELETE "http://127.0.0.1:8001/sessions/session-001"
```

### Advanced Document Indexing & Retrieval Architectures

New endpoints under `rag_service/advanced_indexing/` (isolated per-strategy Qdrant collections, or `"backend": "numpy"` when `cygrpc` is blocked locally on Windows):

- `POST /index/parent-child` — index child chunks (400 chars, overlap 50) linked to parent blocks (2000 chars) in JSON
- `POST /index/small-to-big` — index ordered small chunks (used by `flat` and `small_to_big`)
- `POST /index/sentence-window` — index individual sentences with neighbor metadata
- `POST /index/contextual` — generate cached contextual prefixes + dense & BM25 indexes (returns original content as evidence)
- `POST /index/multi-vector` — index `original`, `title`, `summary`, and `hypothetical_question` vectors per section (fair `max` / `rrf` parent aggregation)
- `POST /index/hierarchical` — build 3-level hierarchy (`L1` doc summary → `L2` section summary → `L3` original chunks)
- `POST /search/architecture` — query any strategy (`flat`, `parent_child`, `small_to_big`, `sentence_window`, `contextual`, `multi_vector`, `hierarchical`)
- `POST /search/architecture/compare` — compare all strategies side by side
- `POST /rag/architecture` — run selected architecture + grounded cited answer generation

Run offline architecture demos:

```bash
python -m rag_service.advanced_indexing.examples
```

### Adaptive RAG, Corrective RAG & Self-RAG-Inspired Workflows

New endpoints under `rag_service/intelligent_rag/` (native Python, LangGraph-ready `RAGState`):

- `POST /rag/route` — LLM or deterministic baseline routing (`direct_response`, `basic_rag`, `advanced_rag`, `business_api`, `clarification`, `out_of_scope`)
- `POST /rag/grade/documents` — batch document relevance grading (`relevant`, `partially_relevant`, `irrelevant`)
- `POST /rag/grade/evidence` — evidence sufficiency check (covered, missing, contradictions, suggested query)
- `POST /rag/grade/grounding` — deterministic citation check + LLM claim-level grounding judge
- `POST /rag/grade/answer` — answer relevance/completeness check (separate from grounding)
- `POST /rag/adaptive` — Adaptive RAG router + execution
- `POST /rag/corrective` — CRAG-inspired retrieval correction loop (local KB only, no web search)
- `POST /rag/self` — Self-RAG-inspired reflection/verification loop (accept / regenerate / retrieve more / abstain)
- `POST /rag/intelligent/compare` — compare Basic, Advanced, Adaptive, Corrective, and Self-RAG-inspired workflows

Run offline intelligent RAG demos:

```bash
python -m rag_service.intelligent_rag.examples
```

### LangGraph Fundamentals

New endpoints under `langgraph_service/` (stateful orchestration with `StateGraph`, reducers, conditional edges, `MessagesState`, SSE streaming, and Mermaid visualization; no checkpointing or human-in-the-loop yet):

- `POST /langgraph/basic` — non-LLM `StateGraph` (`START → process → END`)
- `POST /langgraph/chat` — `MessagesState` chatbot with `ChatNVIDIA`
- `POST /langgraph/sequential` — sequential support workflow (`normalize → classify → generate → validate`)
- `POST /langgraph/conditional` — intent-based conditional routing (`billing`, `refund`, `technical`, `account`, `general`, `clarification`)
- `POST /langgraph/rag` — sequential Basic RAG converted to LangGraph
- `POST /langgraph/stream` — Server-Sent Events (`text/event-stream`) streaming `updates` or `values`
- `GET /langgraph/visualize/{graph_name}` — returns Mermaid source (`basic`, `chat`, `sequential`, `conditional`, `support`, `rag`)
- `POST /langgraph/compare` — compares native Python RAG vs. LangGraph RAG

Run offline LangGraph demos:

```bash
python -m langgraph_service.examples
```

### Advanced LangGraph Orchestration

New endpoints under `langgraph_service/advanced/` (cyclic graphs, static/dynamic parallelism, `Send`, `Command`, subgraphs, MapReduce, `RetryPolicy`, `GraphRecursionError`, and fault tolerance; no checkpointing or human-in-the-loop yet):

- `POST /langgraph/cyclic` — bounded Generate → Evaluate → Accept/Retry loop
- `POST /langgraph/parallel` — concurrent `classify`, `sentiment`, `summarize` + barrier `combine`
- `POST /langgraph/fan-out` — BM25 + Dense + Parent-Child fan-out → RRF fan-in (partial-failure tolerant)
- `POST /langgraph/dynamic` — dynamic `Send` subquestion workers (max 5)
- `POST /langgraph/command` — `Command(update=..., goto=...)` routing
- `POST /langgraph/subgraph` — reusable `billing`, `refund`, `technical`, `knowledge` subgraphs
- `POST /langgraph/map-reduce` — parallel chunk summarization with ordered reduce
- `POST /langgraph/support` — integrated parent customer support workflow
- `POST /langgraph/benchmark` — sequential vs. static parallel latency benchmark
- `GET /langgraph/advanced/visualize/{graph_name}` — Mermaid source for any advanced graph/subgraph

Run offline advanced LangGraph demos:

```bash
python -m langgraph_service.advanced.examples
```

### LangGraph Persistence, Checkpointing & Memory

New endpoints under `langgraph_service/persistence/` (SQLite checkpointing via `langgraph-checkpoint-sqlite`, UUID threads, `StateSnapshot`, history, replay, time-travel branching, durable recovery, and `InMemoryStore` long-term memory):

- `POST /langgraph/threads` — create conversation thread
- `GET /langgraph/threads` — list local demonstration threads
- `POST /langgraph/threads/{thread_id}/chat` — continue persistent SQLite conversation
- `GET /langgraph/threads/{thread_id}/state` — return sanitized `StateSnapshot`
- `GET /langgraph/threads/{thread_id}/history` — return checkpoint lineage
- `POST /langgraph/threads/{thread_id}/state` — apply allowlisted state update (local dev)
- `POST /langgraph/threads/{thread_id}/replay` — replay from selected historical checkpoint
- `POST /langgraph/threads/{thread_id}/branch` — fork a checkpoint with corrected intent
- `DELETE /langgraph/threads/{thread_id}` — delete thread metadata and checkpoints
- `POST /langgraph/persistence/recovery-demo` — controlled failure + checkpoint resume demo
- `POST /langgraph/memory/{customer_id}` — store synthetic customer memory (`InMemoryStore`)
- `GET /langgraph/memory/{customer_id}` — retrieve customer memory across threads
- `DELETE /langgraph/memory/{customer_id}/{key}` — delete a customer memory entry

*(A `thread_id` is NOT authentication or authorization; use synthetic data only. `InMemoryStore` resets on restart.)*

Run offline persistence demos:

```bash
python -m langgraph_service.persistence.examples
```

### Human-in-the-Loop (HITL) Approvals & Safe Write Tools

New endpoints under `langgraph_service/human_in_loop/` (dynamic `interrupt()` / `Command(resume=...)`, deterministic policy engine, persistent SQLite approvals, argument editing with version/hash invalidation, clarification, escalation queue, append-oriented audit log, and atomic backend `Idempotency-Key` support):

- `POST /langgraph/hitl/chat` — start/continue a HITL support workflow
- `GET /langgraph/approvals` / `GET /langgraph/approvals/{action_id}` — inspect approvals
- `POST /langgraph/approvals/{action_id}/approve` — approve exact version & execute
- `POST /langgraph/approvals/{action_id}/reject` — reject without modifying data
- `POST /langgraph/approvals/{action_id}/edit` — edit args, invalidate old approval, re-pause
- `POST /langgraph/approvals/{action_id}/escalate` — transfer to local escalation queue
- `POST /langgraph/threads/{thread_id}/resume` — resume clarification interrupt
- `GET /langgraph/escalations` — list pending escalations
- `GET /langgraph/audit/{thread_id}` — inspect thread audit trail
- `GET /langgraph/hitl/visualize` — Mermaid source for HITL graph

*(Local development only: production requires authenticated reviewers, RBAC, and tamper-evident audit storage.)*

Run offline HITL demos:

```bash
python -m langgraph_service.human_in_loop.examples
```

### Agentic RAG with LangGraph

New endpoints under `langgraph_service/agentic_rag/` (`ToolNode` + `tools_condition`, bounded retrieval planner, `EvidenceManager`, read-only retrieval + business tools, HITL write handoff):

- `POST /langgraph/rag/adaptive`, `/corrective`, `/self`, `/plan`, `/agent`, `/agentic`, `/stream` (SSE), `/compare`
- `GET /langgraph/rag/visualize/{graph_name}` (`adaptive`, `corrective`, `self_rag`, `agent`, `agentic`)

### Advanced Agent Architectures

New endpoints under `langgraph_service/agent_architectures/` (ReAct, Plan-and-Execute, Replanning, Reflection, Reflexion-inspired episodic memory, Evaluator-Optimizer, LLM Compiler-inspired DAG scheduler, Tree of Thoughts beam search, bounded Autonomous Task Agent, and Architecture Router):

- `POST /agents/react`, `/plan-execute`, `/replan`, `/reflection`, `/reflexion`, `/evaluator-optimizer`, `/compiler`, `/tree-search`, `/autonomous`, `/route`, `/execute`, `/compare`
- `GET /agents/visualize/{architecture}` (`react`, `plan_execute`, `reflection`)

Run offline architecture demos:

```bash
python -m langgraph_service.agent_architectures.examples
```

### Multi-Agent Orchestration

New endpoints under `langgraph_service/multi_agent/` (8 specialist agents, `AgentRegistry`, internal `AgentMessage` contract [not A2A], global `MultiAgentBudget`, cross-customer memory isolation, HITL write handoff, and 10 orchestration architectures):

- `POST /multi-agent/{router,supervisor,hierarchical,handoff,swarm,collaborative,generator-critic,debate,orchestrator,blackboard,chat,compare,stream}`
- `GET /multi-agent/registry` & `GET /multi-agent/visualize/{architecture}`

Run offline multi-agent demos:

```bash
python -m langgraph_service.multi_agent.examples
```

### Model Context Protocol (MCP) Demo Endpoints

Convenience FastAPI **MCP-client** endpoints wrapping `mcp_service/server.py` (distinct from the MCP transport endpoint `http://127.0.0.1:8002/mcp`):

- `POST /mcp-demo/hello` — call `say_hello` over STDIO or Streamable HTTP
- `GET /mcp-demo/tools` — list MCP tools (optional `?transport=stdio|streamable-http&agent_id=...`)
- `GET /mcp-demo/resources` — list read-only MCP resources (`policy://refunds`, `policy://subscriptions`)
- `GET /mcp-demo/prompts` — list reusable MCP prompt templates
- `POST /mcp-demo/invoke` — invoke a read-only MCP tool (enforces `AGENT_MCP_ALLOWLISTS` when `agent_id` is passed)
- `POST /mcp-demo/chat` — run LangGraph `StateGraph` + `langchain-mcp-adapters` + `ChatNVIDIA` (requires live `NVIDIA_API_KEY` and tool-calling model)
- `GET /mcp-demo/health` — probe STDIO lifecycle and localhost Streamable HTTP reachability

See [docs/mcp_fundamentals.md](../docs/mcp_fundamentals.md) for the complete MCP guide and Inspector instructions.

### Advanced MCP Demo Endpoints

Authenticated learning/debugging endpoints wrapping `MCPGateway` (distinct from MCP transport `/mcp`):

- `GET /mcp-advanced/servers` — registered logical servers + RFC 9728-style protected resource metadata
- `GET /mcp-advanced/tools` — qualified tools across `customer`, `billing`, and `knowledge` servers
- `POST /mcp-advanced/invoke` — bearer-token protected gateway tool call (scope, ownership, timeout, audit, tracing)
- `POST /mcp-advanced/chat` — bearer-token protected LangGraph Supervisor + Billing/Account/Knowledge/Verification workflow
- `POST /mcp-advanced/investigate` — bearer-token protected 5-stage read-only account investigation
- `GET /mcp-advanced/traces/{request_id}` — bearer-token protected console trace spans, audit trail, and metrics snapshot
- `GET /mcp-advanced/health` — gateway registry summary

See [docs/advanced_mcp.md](../docs/advanced_mcp.md) for full architecture, security notes, and interview questions.

### Agent-to-Agent (A2A) Demo Endpoints

Convenience FastAPI endpoints mounted from `a2a_service/supervisor/api.py` (actual A2A protocol endpoints run independently on ports `8101` Billing and `8102` Refund):

- `POST /a2a-demo/chat` — Supervisor discovers Billing & Refund Agent Cards, delegates payment investigation + refund eligibility, returns grounded synthesis
- `GET /a2a-demo/agents` — discover allowlisted Billing and Refund Agent Cards
- `GET /a2a-demo/tasks/{task_id}` — inspect SQLite-persisted or remote A2A task state
- `POST /a2a-demo/tasks/{task_id}/cancel` — request cancellation of an active read-only A2A task
- `GET /a2a-demo/health` — probe Billing & Refund A2A agent reachability

See [docs/a2a_fundamentals.md](../docs/a2a_fundamentals.md) for the complete A2A learning guide.

### Context Engineering Endpoints

Mounted from `context_engineering/api.py`:

- `POST /context/count-tokens`, `/compress`, `/optimize-tool-output`, `/evaluate`
- `POST /context/assemble`, `/summarize`, `/compact`, `/retrieve-memory` *(bearer-auth & customer-scope protected)*
- `GET /context/budget`, `GET /context/metrics`

See [docs/context_engineering.md](../docs/context_engineering.md) for full architecture, evaluation, and interview questions.

### Multimodal AI Endpoints

Mounted from `multimodal_service/router.py` (all endpoints require Bearer auth & customer isolation; private storage only):

- `POST /multimodal/upload` (multipart/form-data, magic-byte & dimension/page/duration validation)
- `POST /multimodal/analyze-image`, `/analyze-pdf`, `/extract-invoice`, `/analyze-statement`
- `POST /multimodal/transcribe`, `/synthesize-speech`, `/chat`, `/search-document`
- `GET /multimodal/files/{file_id}`

See [docs/multimodal_ai.md](../docs/multimodal_ai.md) for architecture and interview questions.

### AI Security & Guardrails Endpoints

Mounted from `security/api.py`:

- `POST /security/{check-input,check-output,authorize-tool,evaluate}` (authenticated; `/evaluate` requires `support_agent`/`admin`)
- `GET /security/audit/{request_id}` (`admin` role required)
- `GET /security/health`

See [docs/ai_security.md](../docs/ai_security.md) for the CloudDesk threat model and red-team guide.

### Operational & Deployment Endpoints

Mounted from `deployment/ops_api.py`:

- `GET /health/live`, `GET /health/ready`, `GET /health/startup`
- `GET /metrics` (Prometheus text exposition format)
- `GET /version` (no secrets exposed)

See [docs/deployment.md](../docs/deployment.md), [docs/operations.md](../docs/operations.md), and [docs/disaster_recovery.md](../docs/disaster_recovery.md).
