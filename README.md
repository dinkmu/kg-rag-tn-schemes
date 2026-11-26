# Tamil Nadu Government Schemes — Knowledge Graph RAG Chatbot

A modular **Knowledge Graph Retrieval-Augmented Generation (KG-RAG)** chatbot for Tamil Nadu government welfare and industrial schemes (`tn.gov.in`). The system scrapes scheme records into a **Neo4j AuraDB** knowledge graph, translates natural-language questions into Cypher queries with **LangChain (`GraphCypherQAChain`)**, enforces input/output safety policies using **NVIDIA NeMo Guardrails**, and validates answer quality with **DeepEval**.

---

## Architecture & Pipeline

```text
tn.gov.in Scheme Pages (53 Unique Schemes)
        │
        ▼
[1. Web Scraper & Extractor]  ──► Structured Scheme Entities & Relationships
        │
        ▼
[2. Neo4j AuraDB Graph]       ──► (:Scheme)-[:MANAGED_BY|TARGETS|PROVIDES|REQUIRES]->(...)
        │
        ▼
[3. NVIDIA NeMo Guardrails]   ──► Input Rail (Blocks prompt injections & unsafe queries)
        │
        ▼
[4. LangChain Cypher QA]      ──► Natural Language → Cypher → Grounded Answer + URLs
        │
        ▼
[5. Output Rail & DeepEval]   ──► Output Moderation + Faithfulness & Relevancy Metrics
```

---

## Key Features

- **Automated Web Scraping & Graph Modeling:** Crawls paginated scheme listings (`scheme_list.php`) and detail pages (`scheme_details.php`), deduplicating by `scheme_id` across all **53 schemes** (Agriculture, Farmers Welfare, and MSME/Industrial sectors).
- **Rich Neo4j Knowledge Graph:** Stores `:Scheme` nodes (`scheme_id`, `name`, `url`, `details`, `sponsored_by`, `how_to_apply`) connected via `:MANAGED_BY`, `:TARGETS`, `:PROVIDES`, and `:REQUIRES` relationships.
- **Precision Cypher Generation:** Uses case-insensitive partial matching (`CONTAINS`) and explicit quota/beneficiary filters (e.g., `SC/ST`, `Small/Marginal farmers`, `Farm Women`) with automatic AuraDB connection retry handling.
- **Dual-Stage Safety Guardrails:** Combines deterministic prompt-injection detection with **NVIDIA NeMo Guardrails** (`self_check_input` and `self_check_output`) to block jailbreaks, system-prompt extraction, and unsafe content before database execution.
- **Automated QA & RAG Triad Evaluation:** Includes an end-to-end test suite (`tests/qa_suite.py`) verifying database schema integrity, guardrail blocking, domain accuracy, and **DeepEval** metrics (`FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualRelevancyMetric`).

---

## Project Structure

```text
tn-schemes-kg-rag/
├── config/
│   └── config.yml            # NVIDIA NeMo Guardrails model, rails, and prompt configs
├── src/
│   ├── __init__.py
│   ├── scraper.py            # Scrapes & extracts structured data for all 53 TN schemes
│   ├── graph_store.py        # Neo4j AuraDB ingestion & GraphCypherQAChain setup
│   ├── guardrails_rag.py     # GuardrailedGraphRAG wrapper with input/output rails & retry
│   ├── evaluator.py          # DeepEval evaluation runner
│   └── main.py               # Entrypoint for ingestion, evaluation, and interactive CLI
├── tests/
│   └── qa_suite.py           # Automated 4-layer QA & DeepEval RAG Triad verification
├── .env.example              # Environment variable template
├── .gitignore
└── requirements.txt
```

---

## Setup & Installation

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/<your-username>/tn-schemes-kg-rag.git
cd tn-schemes-kg-rag

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your credentials:
```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=your_openai_api_key_here
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password_here
FORCE_REINGEST=true
```
> **Note:** Set `FORCE_REINGEST=true` on your first run to scrape and populate all 53 schemes into Neo4j AuraDB. Set `FORCE_REINGEST=false` on subsequent runs to query the existing graph directly.

---

## Usage

### Run the Interactive Chatbot
```bash
python -m src.main
```

### Example Queries
- *"List all schemes stored in the database."*
- *"Which schemes target small and marginal farmers or SC/ST farmers?"*
- *"What are the subsidy details and application process for Production of Foundation Seeds?"*
- *"Which schemes provide subsidies for irrigation pipes, gypsum, or plant protection equipment?"*

---

## Quality Assurance & Evaluation

Run the automated 4-layer QA suite (AuraDB data integrity, NeMo Guardrails adversarial tests, domain accuracy assertions, and DeepEval RAG Triad metrics):

```bash
python -m tests.qa_suite
```

### QA Verification Coverage
1. **Database Integrity:** Verifies all 53 unique `:Scheme` nodes exist with non-empty `details` and valid source URLs.
2. **Guardrail Enforcement:** Confirms prompt injections and malicious queries are blocked (`blocked=True`) without reaching Neo4j.
3. **Domain Retrieval & Abstention:** Validates quota allocations (e.g., 24% SC/ST, 20% farm women), subsidy caps, application offices, and grounded abstention on out-of-domain queries.
4. **DeepEval RAG Triad:** Evaluates **Faithfulness**, **Answer Relevancy**, and **Contextual Relevancy** against a `0.70` quality threshold.

---

## Tech Stack

- **LLM & Orchestration:** OpenAI (`gpt-4o-mini`), LangChain (`langchain-neo4j`, `GraphCypherQAChain`)
- **Knowledge Graph:** Neo4j AuraDB
- **Safety & Guardrails:** NVIDIA NeMo Guardrails
- **Web Scraping:** Requests, BeautifulSoup4
- **Evaluation:** DeepEval