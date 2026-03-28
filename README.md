# 🛡️ Insurance Claim Prediction & Multilingual QA

An AI-driven system for insurance claim outcome prediction and multilingual question answering, built on a **Retrieval-Augmented Generation (RAG)** pipeline with heterogeneous data sources.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🌐 Multilingual QA | Detect, answer, and reply in 50+ languages |
| 🔮 Claim Prediction | RandomForest ML model: approved / denied / under_review |
| 🧠 Local LLM | Ollama `llama3.1:8b` — no API key required |
| 📚 RAG Pipeline | ChromaDB + HuggingFace multilingual embeddings |
| 🕸️ Web Search | Tavily integration for real-time policy updates |
| 🗄️ Hybrid Data | SQLite (structured claims) + MongoDB (adjuster notes) |
| 🔀 Orchestration | LangGraph `StateGraph` multi-agent pipeline |
| 📊 Evaluation | RAGAS metrics + LLM-as-a-Judge fallback |
| 🐳 Docker | Full `docker-compose` deployment |

---

## 🗂️ Project Structure

```
insurance-claim-ai/
├── agents/                        # Business logic
│   ├── orchestrator.py            # LangGraph StateGraph — routes all queries
│   ├── claim_prediction_agent.py  # RandomForest ML prediction
│   ├── qa_agent.py                # RAG answer generation via Ollama
│   ├── retrieval_agent.py         # ChromaDB semantic retrieval
│   └── data_ingestion_agent.py    # Seeds all data sources
├── tools/                         # Reusable utilities
│   ├── vector_store.py            # ChromaDB wrapper class
│   ├── embeddings.py              # HuggingFace sentence-transformers
│   ├── llm_client.py              # Ollama API wrapper
│   ├── sql_connector.py           # SQLAlchemy wrapper class
│   ├── mongo_connector.py         # MongoDB wrapper class
│   ├── web_search.py              # Tavily search wrapper
│   └── translator.py              # Language detect + translate
├── api/                           # FastAPI backend
│   ├── main.py                    # App factory + lifespan startup
│   ├── models.py                  # Pydantic request/response schemas
│   └── routes/
│       ├── qa.py                  # POST /ask, POST /predict
│       ├── claims.py              # CRUD /claims
│       └── admin.py               # Health, ingest, train
├── ui/                            # Streamlit frontend
│   ├── app.py                     # Multi-page Streamlit app
│   ├── api_client.py              # HTTP client — all API calls
│   └── components.py              # Reusable UI components
├── evaluation/
│   └── ragas_evaluator.py         # RAGAS + LLM-as-a-Judge evaluation
├── data/                          # Local storage (gitignored)
├── .env.example                   # Placeholder env vars
├── requirements.txt
├── Dockerfile                     # API container
├── Dockerfile.ui                  # UI container
└── docker-compose.yml             # Full stack deployment
```

---

## 🚀 Quick Start (Local)

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai) installed and running
- MongoDB (optional — system degrades gracefully without it)

### 1. Clone and set up environment

```bash
git clone <your-repo-url>
cd insurance-claim-ai

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — add your TAVILY_API_KEY if you have one (optional)
```

### 3. Start Ollama and pull the model

```bash
ollama serve                       # Start Ollama daemon
ollama pull llama3.1:8b            # ~4.7 GB — takes a few minutes
```

### 4. Start the FastAPI backend

```bash
python -m api.main
# → http://localhost:8000
# → API docs: http://localhost:8000/docs
```

On first boot the API automatically:
- Seeds the vector store with insurance knowledge
- Inserts sample claims into SQLite
- Trains the ML model

### 5. Start the Streamlit frontend (new terminal)

```bash
streamlit run ui/app.py
# → http://localhost:8501
```

---

## 🐳 Docker Deployment

```bash
# Copy and fill in your env file
cp .env.example .env

# Build and start all services
docker-compose up --build

# Services:
# - Ollama LLM:    http://localhost:11434
# - FastAPI API:   http://localhost:8000
# - Streamlit UI:  http://localhost:8501
# - MongoDB:       localhost:27017
```

> **Note:** The first run pulls `llama3.1:8b` (~4.7 GB) inside the `ollama-pull` container. This can take 5–10 minutes depending on your connection.

---

## 🔌 API Reference

### Multilingual Q&A

```bash
POST /api/v1/ask
Content-Type: application/json

{
  "query": "¿Qué documentos necesito para una reclamación médica?"
}
```

### Claim Prediction

```bash
POST /api/v1/predict
Content-Type: application/json

{
  "claimant_age": 35,
  "claim_type": "medical",
  "claim_amount": 4500.0,
  "policy_premium": 1200.0,
  "years_insured": 5,
  "num_previous_claims": 1,
  "incident_severity": "moderate",
  "query": "Will my claim be approved?"
}
```

### Admin Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/admin/health` | System health check |
| POST | `/api/v1/admin/ingest` | Run data ingestion |
| POST | `/api/v1/admin/train` | Train ML model |
| GET | `/api/v1/claims` | List all claims |
| GET | `/api/v1/claims/stats/summary` | Aggregate statistics |

---

## 🧪 Evaluation

```bash
# Run RAGAS evaluation (requires running API + Ollama)
python -m evaluation.ragas_evaluator

# Results saved to: data/eval_results.json
```

**Metrics evaluated:**
- **Faithfulness** — Is the answer grounded in retrieved context?
- **Answer Relevancy** — Does the answer address the question?
- **Context Precision** — Are retrieved docs relevant to the query?
- **Context Recall** — Do retrieved docs cover the ground truth?

Falls back to **LLM-as-a-Judge** scoring if RAGAS is unavailable.

---

## 🏗️ Architecture

```
User Query (any language)
        │
        ▼
┌──────────────────────────────────────────────┐
│           LangGraph Orchestrator             │
│                                              │
│  detect_language → translate_query           │
│        │                                     │
│  route_intent (qa / prediction / both)       │
│        │                          │          │
│  retrieve_docs               predict_claim   │
│        │                          │          │
│  [web_search if needed]           │          │
│        │                          │          │
│  generate_answer ←────────────────┘          │
│        │                                     │
│  translate_answer                            │
└──────────────────────────────────────────────┘
        │
        ▼
   Final Response (in user's original language)
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph `StateGraph` |
| LLM | Ollama `llama3.1:8b` (local, free) |
| Embeddings | HuggingFace `paraphrase-multilingual-MiniLM-L12-v2` |
| Vector Store | ChromaDB (persistent) |
| SQL Database | SQLite via SQLAlchemy |
| NoSQL Database | MongoDB |
| Web Search | Tavily |
| ML Model | scikit-learn RandomForestClassifier |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit + Plotly |
| Evaluation | RAGAS + LLM-as-a-Judge |
| Deployment | Docker + docker-compose |

---

## 📝 License

MIT License — see `LICENSE` for details.
