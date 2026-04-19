"""
L&D RAG Comparison App
Streamlit UI comparing Traditional RAG vs Knowledge Graph RAG
on L&D / HR training data.
"""

import os
import time
import streamlit as st
from dotenv import load_dotenv
from traditional_rag import TraditionalRAG
from knowledge_graph import KnowledgeGraphRAG

load_dotenv()

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="L&D RAG Comparison",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8f9fa;
    border: 1px solid #e9ecef;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
.trad-header {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 12px 18px;
    border-radius: 10px;
    font-weight: 600;
    font-size: 1rem;
    margin-bottom: 12px;
}
.kg-header {
    background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%);
    color: white;
    padding: 12px 18px;
    border-radius: 10px;
    font-weight: 600;
    font-size: 1rem;
    margin-bottom: 12px;
}
.answer-box {
    background: #ffffff;
    border: 1px solid #dee2e6;
    border-radius: 8px;
    padding: 16px;
    min-height: 160px;
    font-size: 0.93rem;
    line-height: 1.6;
}
.chunk-box {
    background: #f1f3f5;
    border-left: 3px solid #667eea;
    padding: 8px 12px;
    border-radius: 4px;
    font-size: 0.8rem;
    margin-bottom: 6px;
    line-height: 1.5;
}
.cypher-box {
    background: #1e1e2e;
    color: #cdd6f4;
    padding: 14px;
    border-radius: 8px;
    font-family: monospace;
    font-size: 0.82rem;
    line-height: 1.6;
    white-space: pre-wrap;
    word-break: break-word;
}
.result-row {
    background: #e8f5e9;
    border-left: 3px solid #11998e;
    padding: 6px 12px;
    border-radius: 4px;
    font-size: 0.8rem;
    margin-bottom: 4px;
    font-family: monospace;
}
.winner-badge {
    display: inline-block;
    background: #38ef7d;
    color: #0a3622;
    padding: 4px 14px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 0.85rem;
}
.stat-pill {
    display: inline-block;
    background: #e9ecef;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    margin: 2px;
    color: #495057;
}
</style>
""", unsafe_allow_html=True)

# ── Demo questions ────────────────────────────────────────────────
DEMO_QUESTIONS = [
    "Which employees are missing SAP MM skills and have completed Procurement Basics?",
    "What training courses should Ravi Kumar take next and why?",
    "Which courses does Priya Nair still need to become eligible for a senior role?",
    "List all employees in Supply Chain who have skill gaps.",
    "What is the full prerequisite chain to enroll in SAP MM Advanced?",
    "Which employees across all departments are missing SAP-related skills?",
    "Who can be fast-tracked into SAP CO training based on their current skills?",
    "What skills does the Finance Analyst role require and who currently meets them?",
    "Show me the career progression path for an L&D Coordinator.",
    "Which employees have completed more than 3 courses?"
]

DATA_PATH = "sample_data/ld_knowledge_base.txt"

# ── Session state ─────────────────────────────────────────────────
def init_state():
    defaults = {
        "rag": None, "kg": None,
        "systems_ready": False, "kg_built": False,
        "history": [], "last_result": None
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/graduation-cap.png", width=64)
    st.title("L&D RAG Comparison")
    st.caption("Traditional RAG vs Knowledge Graph RAG")

    st.divider()
    st.subheader("⚙️ Configuration")

    openai_key = st.text_input(
        "OpenAI API Key", type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Required for both systems"
    )
    neo4j_uri = st.text_input(
        "Neo4j URI",
        value=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        help="e.g. bolt://localhost:7687 or neo4j+s://xxx.databases.neo4j.io"
    )
    neo4j_user = st.text_input(
        "Neo4j Username",
        value=os.getenv("NEO4J_USERNAME", "neo4j")
    )
    neo4j_pass = st.text_input(
        "Neo4j Password", type="password",
        value=os.getenv("NEO4J_PASSWORD", "")
    )
    model_choice = st.selectbox(
        "LLM Model",
        ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
        index=0
    )

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        if st.button("🚀 Initialize", use_container_width=True,
                     disabled=not (openai_key and neo4j_uri and neo4j_pass)):
            with st.spinner("Setting up Traditional RAG…"):
                try:
                    rag = TraditionalRAG(
                        openai_api_key=openai_key,
                        model_name=model_choice,
                        embedding_model="text-embedding-3-small"
                    )
                    docs = rag.load_documents(DATA_PATH)
                    rag.build_index(docs)
                    st.session_state.rag = rag
                    st.success(f"✅ RAG ready ({len(docs)} chunks)")
                except Exception as e:
                    st.error(f"RAG error: {e}")

            with st.spinner("Connecting to Neo4j…"):
                try:
                    kg = KnowledgeGraphRAG(
                        neo4j_uri=neo4j_uri,
                        neo4j_user=neo4j_user,
                        neo4j_password=neo4j_pass,
                        openai_api_key=openai_key,
                        model_name=model_choice
                    )
                    st.session_state.kg = kg
                    stats = kg.get_stats()
                    st.session_state.kg_built = stats["nodes"] > 0
                    if st.session_state.kg_built:
                        st.success(f"✅ KG connected ({stats['nodes']} nodes)")
                    else:
                        st.info("Neo4j connected. Build graph below.")
                    st.session_state.systems_ready = True
                except Exception as e:
                    st.error(f"Neo4j error: {e}")

    with col2:
        if st.button("🗺️ Build Graph", use_container_width=True,
                     disabled=st.session_state.kg is None):
            with st.spinner("Building Knowledge Graph…"):
                try:
                    stats = st.session_state.kg.build_graph(DATA_PATH)
                    st.session_state.kg_built = True
                    st.success(
                        f"✅ Graph built!\n"
                        f"{stats['nodes']} nodes · {stats['relationships']} relationships\n"
                        f"{stats['employees']} employees · {stats['skills']} skills · {stats['courses']} courses"
                    )
                except Exception as e:
                    st.error(f"Build error: {e}")

    if st.session_state.systems_ready:
        st.divider()
        st.subheader("📊 Graph Stats")
        if st.session_state.kg_built:
            try:
                stats = st.session_state.kg.get_stats()
                c1, c2 = st.columns(2)
                c1.metric("Nodes", stats["nodes"])
                c2.metric("Relations", stats["relationships"])
                c1.metric("Employees", stats["employees"])
                c2.metric("Skills", stats["skills"])
                st.metric("Courses", stats["courses"])
            except Exception:
                st.warning("Could not fetch stats.")
        else:
            st.info("Build the graph to see stats.")

    st.divider()
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_result = None
        st.rerun()

# ── Main area ─────────────────────────────────────────────────────
st.title("🎓 L&D RAG Comparison App")
st.caption(
    "Compare how **Traditional RAG** (vector search) and "
    "**Knowledge Graph RAG** (Neo4j graph traversal) answer L&D questions differently."
)

if not st.session_state.systems_ready:
    st.info(
        "👈 Enter your API keys and click **Initialize** in the sidebar to get started.\n\n"
        "Then click **Build Graph** to populate the Neo4j knowledge graph."
    )

    st.subheader("Sample questions you can ask:")
    cols = st.columns(2)
    for i, q in enumerate(DEMO_QUESTIONS[:6]):
        cols[i % 2].markdown(f"- {q}")
    st.stop()

# ── Query panel ───────────────────────────────────────────────────
st.subheader("Ask a Question")

tab_demo, tab_custom = st.tabs(["📋 Demo Questions", "✏️ Custom Question"])

with tab_demo:
    selected_q = st.selectbox(
        "Pick a demo question:",
        ["— Select —"] + DEMO_QUESTIONS
    )
    run_demo = st.button("▶ Run Comparison", key="run_demo",
                         disabled=(selected_q == "— Select —"))
    question_to_run = selected_q if run_demo else None

with tab_custom:
    custom_q = st.text_area(
        "Type your question:",
        placeholder="e.g. Which employees in HR are missing SAP-related skills?",
        height=90
    )
    top_k = st.slider("Chunks retrieved (Traditional RAG)", 3, 10, 5)
    run_custom = st.button("▶ Run Comparison", key="run_custom",
                           disabled=not custom_q.strip())
    if run_custom:
        question_to_run = custom_q.strip()

# ── Run comparison ────────────────────────────────────────────────
if question_to_run and question_to_run != "— Select —":
    if not st.session_state.kg_built:
        st.warning("⚠️ Knowledge Graph not built yet. Go to sidebar and click **Build Graph**.")
        st.stop()

    st.divider()
    st.subheader(f"💬 Question: *{question_to_run}*")

    col_trad, col_kg = st.columns(2)

    with col_trad:
        st.markdown('<div class="trad-header">🔍 Traditional RAG — Vector Search</div>',
                    unsafe_allow_html=True)
        with st.spinner("Retrieving chunks and generating answer…"):
            t_start = time.time()
            try:
                trad_result = st.session_state.rag.query(question_to_run, top_k=top_k)
            except Exception as e:
                trad_result = {"answer": f"Error: {e}", "total_time": 0,
                               "retrieved_chunks": [], "num_chunks": 0,
                               "retrieval_time": 0, "generation_time": 0}

        # Answer
        st.markdown("**Answer:**")
        st.markdown(f'<div class="answer-box">{trad_result["answer"]}</div>',
                    unsafe_allow_html=True)

        # Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("⏱ Total", f"{trad_result['total_time']:.1f}s")
        m2.metric("📄 Chunks", trad_result.get("num_chunks", 0))
        m3.metric("🔎 Retrieval", f"{trad_result.get('retrieval_time', 0):.2f}s")

        # Retrieved chunks
        with st.expander("📄 Retrieved Chunks"):
            for i, chunk in enumerate(trad_result.get("retrieved_chunks", []), 1):
                st.markdown(
                    f'<div class="chunk-box"><b>Chunk {i}:</b> {chunk[:300]}…</div>',
                    unsafe_allow_html=True
                )

    with col_kg:
        st.markdown('<div class="kg-header">🕸️ Knowledge Graph RAG — Neo4j Traversal</div>',
                    unsafe_allow_html=True)
        with st.spinner("Generating Cypher query and traversing graph…"):
            try:
                kg_result = st.session_state.kg.query(question_to_run)
            except Exception as e:
                kg_result = {"answer": f"Error: {e}", "total_time": 0,
                             "cypher_query": "", "graph_results": [],
                             "num_results": 0, "cypher_gen_time": 0,
                             "graph_query_time": 0, "generation_time": 0, "error": str(e)}

        # Answer
        st.markdown("**Answer:**")
        st.markdown(f'<div class="answer-box">{kg_result["answer"]}</div>',
                    unsafe_allow_html=True)

        # Metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("⏱ Total", f"{kg_result['total_time']:.1f}s")
        m2.metric("🔗 Graph Results", kg_result.get("num_results", 0))
        m3.metric("🕸 Query Time", f"{kg_result.get('graph_query_time', 0):.2f}s")

        if kg_result.get("error"):
            st.error(f"Cypher error: {kg_result['error']}")

        # Cypher query
        with st.expander("🔑 Cypher Query Used"):
            st.markdown(
                f'<div class="cypher-box">{kg_result.get("cypher_query", "")}</div>',
                unsafe_allow_html=True
            )

        # Graph results
        with st.expander("🗂️ Raw Graph Results"):
            for row in kg_result.get("graph_results", [])[:15]:
                st.markdown(
                    f'<div class="result-row">{row}</div>',
                    unsafe_allow_html=True
                )

    # ── Winner analysis ───────────────────────────────────────────
    st.divider()
    st.subheader("🏆 Side-by-Side Analysis")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Speed**")
        trad_t = trad_result["total_time"]
        kg_t   = kg_result["total_time"]
        winner = "Traditional RAG" if trad_t < kg_t else "Knowledge Graph RAG"
        st.markdown(f"Traditional: `{trad_t:.1f}s`  |  KG: `{kg_t:.1f}s`")
        st.markdown(f"Faster: **{winner}**")

    with c2:
        st.markdown("**Data precision**")
        kg_n = kg_result.get("num_results", 0)
        st.markdown(f"KG returned **{kg_n} precise rows** from the graph.")
        st.markdown(f"Traditional retrieved **{trad_result.get('num_chunks',0)} text chunks**.")

    with c3:
        st.markdown("**Best for this question?**")
        relational_keywords = [
            "related", "depend", "connect", "missing", "eligible",
            "prerequisite", "progression", "path", "which employees",
            "who has", "who can", "career", "gap", "workflow"
        ]
        is_relational = any(kw in question_to_run.lower() for kw in relational_keywords)
        if is_relational:
            st.markdown(
                '<span class="winner-badge">🕸 Knowledge Graph RAG wins</span>',
                unsafe_allow_html=True
            )
            st.caption("Relationship-based question detected.")
        else:
            st.markdown(
                '<span class="winner-badge" style="background:#667eea;color:white">🔍 Traditional RAG competitive</span>',
                unsafe_allow_html=True
            )
            st.caption("Factual lookup — vector search sufficient.")

    # Save to history
    st.session_state.history.append({
        "question": question_to_run,
        "trad_answer": trad_result["answer"],
        "kg_answer":   kg_result["answer"],
        "trad_time":   trad_result["total_time"],
        "kg_time":     kg_result["total_time"],
        "kg_results":  kg_result.get("num_results", 0),
        "cypher":      kg_result.get("cypher_query", "")
    })

# ── History ───────────────────────────────────────────────────────
if st.session_state.history:
    st.divider()
    st.subheader("📜 Session History")
    for i, h in enumerate(reversed(st.session_state.history), 1):
        with st.expander(f"Q{i}: {h['question'][:80]}…"):
            hc1, hc2 = st.columns(2)
            hc1.markdown("**Traditional RAG**")
            hc1.write(h["trad_answer"])
            hc1.caption(f"Time: {h['trad_time']:.1f}s")
            hc2.markdown("**Knowledge Graph RAG**")
            hc2.write(h["kg_answer"])
            hc2.caption(f"Time: {h['kg_time']:.1f}s · {h['kg_results']} graph results")
            if h["cypher"]:
                st.code(h["cypher"], language="cypher")
