# L&D RAG Comparison App

Compare **Traditional RAG** (vector search via ChromaDB) against **Knowledge Graph RAG** (Neo4j graph traversal) on real L&D / HR training data.

---

## What this app does

| Feature | Traditional RAG | Knowledge Graph RAG |
|---|---|---|
| Storage | ChromaDB (vector index) | Neo4j (graph database) |
| Retrieval | Top-K similar chunks | Cypher graph traversal |
| Best at | "What is X?" | "How does X relate to Y?" |
| Data | Text chunks | Nodes + Relationships |

---

## Prerequisites

### 1. Python 3.10+
```bash
python --version
```

### 2. OpenAI API key
Get one at https://platform.openai.com/api-keys

### 3. Neo4j Database
**Option A — Local (free):**
Download Neo4j Desktop from https://neo4j.com/download/
- Create a new project → Add Database → Local DBMS
- Set a password, start the database
- URI: `bolt://localhost:7687`

**Option B — Cloud (free tier):**
Sign up at https://neo4j.com/cloud/platform/aura-graph-database/
- Create a free AuraDB instance
- Copy the connection URI (starts with `neo4j+s://`)
- Download the credentials file

---

## Setup

```bash
# 1. Clone or unzip this folder
cd ld_rag_app

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
copy .env.example .env      # Windows
# cp .env.example .env      # Mac/Linux
# Edit .env and fill in your keys

# 5. Run the app
streamlit run app.py
```

The app opens at http://localhost:8501

---

## How to use

1. Enter your API keys in the sidebar (or they auto-load from `.env`)
2. Click **Initialize** — this sets up both RAG systems
3. Click **Build Graph** — this populates Neo4j with employees, skills, courses
4. Pick a demo question or type your own
5. Click **Run Comparison** — both systems answer simultaneously
6. See the answer, retrieved chunks / Cypher query, timing, and winner analysis

---

## Project structure

```
ld_rag_app/
├── app.py                  # Streamlit UI
├── traditional_rag.py      # ChromaDB + OpenAI vector RAG
├── knowledge_graph.py      # Neo4j + OpenAI graph RAG
├── requirements.txt
├── .env.example
└── sample_data/
    └── ld_knowledge_base.txt   # 6 employees, 12 skills, 12 courses
```

---

## Sample questions to try

**Where KG RAG wins (relationship questions):**
- "Which employees are missing SAP MM skills and have completed Procurement Basics?"
- "What is the full prerequisite chain to enroll in SAP MM Advanced?"
- "Who can be fast-tracked into SAP CO training based on their current skills?"
- "Show me the career progression path for an L&D Coordinator."

**Where Traditional RAG is competitive (factual lookups):**
- "What is SAP Enable Now used for?"
- "How many hours is the SAP CO Basics course?"
- "What does the training budget policy say?"

---

## Troubleshooting

**ChromaDB error on Windows:**
```bash
pip install chromadb --upgrade
```

**Neo4j connection refused:**
- Make sure Neo4j Desktop database is started (green play button)
- Check URI is `bolt://localhost:7687` (not http)

**OpenAI rate limit:**
- Switch model to `gpt-4o-mini` in the sidebar for lower cost

**Graph query error:**
- Click **Build Graph** again to rebuild from scratch
- Check Neo4j browser at http://localhost:7474 to inspect the graph
