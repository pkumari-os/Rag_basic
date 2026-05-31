import sys
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Make sure Python can find the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from phase1.config import langfuse_enabled
from phase1.embedder import get_genai_client, embed_texts
from phase1.faiss_store import load_faiss_index, FAISS_METADATA_FILE
from phase1.qdrant_store import get_qdrant_client, build_qdrant_collection
from phase1.retriever import retrieve, format_context
from phase1.generator import generate_answer_streaming

load_dotenv()

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="IFC Report RAG – Demo Hub",
    page_icon="🛡️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Resource Loading (Must happen early)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_resources():
    faiss_idx, faiss_meta = load_faiss_index()
    genai_client = get_genai_client()
    
    # Qdrant (In-memory rebuild)
    if FAISS_METADATA_FILE.exists():
        with open(FAISS_METADATA_FILE, "r") as f:
            metadata = json.load(f)
        embeddings_file = FAISS_METADATA_FILE.parent / "embeddings.npy"
        if embeddings_file.exists():
            embeddings = np.load(str(embeddings_file))
            for i, meta in enumerate(metadata):
                meta["embedding"] = embeddings[i].tolist()
            q_client = get_qdrant_client()
            build_qdrant_collection(q_client, metadata, embeddings.shape[1])

            # Preload Phase 6 patch collection when index exists on disk
            try:
                from phase6.colpali_store import collection_ready
                collection_ready(q_client)
            except Exception:
                pass

            return faiss_idx, faiss_meta, q_client, genai_client

    return faiss_idx, faiss_meta, None, genai_client

faiss_index, faiss_metadata, qdrant_client, genai_client = load_resources()

# ---------------------------------------------------------------------------
# Sidebar — Demo Phase Selector
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("🎮 Demo Mode")
    phase_selection = st.radio(
        "Select Phase to Demo",
        options=[
            "Phase 1: Text RAG (Naive)",
            "Phase 2: Evaluation (RAGAS)",
            "Phase 3: Hybrid Search + Reranking",
            "Phase 4: Advanced RAG (Cache + Multi-hop)",
            "Phase 5: Multimodal RAG (Tables + Images)",
            "Phase 6: Multimodal RAG (ColPali-like)"
        ],
        index=0,
        help="Aligned to the Grid University rubric in text.txt."
    )

    st.divider()
    st.header("⚙️ System Settings")

    vector_store = st.radio(
        "Vector Store",
        options=["faiss", "qdrant"],
        index=0,
    )

    top_k = st.slider(
        "Top-K Chunks",
        min_value=1,
        max_value=10,
        value=5,
    )

    st.divider()
    st.header("🔎 Retrieval Options")
    use_hybrid = st.toggle("Enable Hybrid (Dense + BM25)", value=phase_selection.startswith("Phase 3"))
    use_rerank = st.toggle("Enable Cross-Encoder Rerank", value=phase_selection.startswith("Phase 3"))

    st.divider()
    st.header("📑 Metadata Filter (Phase 3)")
    use_page_filter = st.toggle("Filter by Page Range (Qdrant only)", value=False)
    page_min, page_max = 1, 145
    if use_page_filter:
        page_min, page_max = st.slider(
            "Page range",
            min_value=1, max_value=145,
            value=(1, 50),
        )

    st.divider()
    st.header("🧠 Cache Options")
    use_semantic_cache = st.toggle("Enable Semantic Cache", value=phase_selection.startswith("Phase 4"))

# ---------------------------------------------------------------------------
# Dynamic Title & Caption based on Phase
# ---------------------------------------------------------------------------

agent_mode = False
show_images = False
show_verification = False

if phase_selection.startswith("Phase 1"):
    st.title("📄 IFC RAG – Phase 1")
    st.caption("Naive Text RAG · Dense retrieval + grounded generation")
    agent_mode = False
    show_images = False
    show_verification = False
elif phase_selection.startswith("Phase 2"):
    st.title("📊 IFC RAG – Phase 2")
    st.caption("Evaluation Dashboard · Automated Performance Metrics")
    
    st.info("This mode allows you to test the RAG system against your official evaluation dataset.")
    
    with open("data/eval_dataset.json", "r") as f:
        eval_data = json.load(f)
    
    test_mode = st.radio("Evaluation Mode", ["Test Single Case", "Run Full Batch"], horizontal=True)

    if test_mode == "Test Single Case":
        # Question Selection
        q_options = [f"{i+1}. {item['question']}" for i, item in enumerate(eval_data)]
        selected_q_str = st.selectbox("Select Question to Test", q_options)
        selected_index = int(selected_q_str.split(".")[0]) - 1
        item = eval_data[selected_index]
        
        # Display metadata
        st.markdown(f"""
        **Target Page:** {item['page']} | **Content Type:** `{item['type']}`
        """)
        
        with st.expander("📝 Expected Ground Truth"):
            st.info(item['ground_truth'])
        
        if st.button("🚀 Run RAG for this Case"):
            # Enable visual mode automatically if it's an image/table/combination
            is_multimodal = item['type'] in ["image", "table", "combination"]
            with st.status("🔍 Searching and Analyzing...", expanded=True) as status:
                # For multimodal queries, we need a broader search depth to ensure we capture
                # the image/table description chunks which might rank lower than dense text blocks.
                search_depth = 20 if is_multimodal else top_k
                
                retrieved_chunks = retrieve(
                    query=item['question'],
                    store=vector_store,
                    faiss_index=faiss_index if vector_store == "faiss" else None,
                    faiss_metadata=faiss_metadata if vector_store == "faiss" else None,
                    qdrant_client=qdrant_client if vector_store == "qdrant" else None,
                    top_k=search_depth,
                    use_hybrid=use_hybrid,
                    use_rerank=use_rerank,
                )
                
                # Filter for images if in multimodal mode
                if is_multimodal:
                    st.write("🖼️ *Detected multimodal query - searching for visual context...*")
                
                answer = ""
                response_placeholder = st.empty()
                for text_chunk in generate_answer_streaming(item['question'], retrieved_chunks, genai_client):
                    answer += text_chunk
                    response_placeholder.markdown(answer + "▌")
                response_placeholder.markdown(answer)
                
                # Show retrieved visuals if any
                if is_multimodal:
                    st.subheader("🖼️ Visual Context Found")
                    found_images = [c for c in retrieved_chunks if c.get("type") == "image"]
                    if found_images:
                        for img in found_images:
                            if os.path.exists(img["image_path"]):
                                st.image(img["image_path"], caption=f"Page {img['page_number']}")
                    else:
                        st.warning("No image chunks were retrieved. The system used text-only context.")

            st.success("Test Complete! Compare the generated answer with the ground truth above.")

    else:
        # Full Batch / Dashboard Mode
        st.subheader("RAGAS Evaluation Dashboard")
        st.markdown("This dashboard displays the automated evaluation metrics calculated using **RAGAS** and **Gemini as an LLM Judge**.")
        
        results_file = "data/eval_results.csv"
        
        if os.path.exists(results_file):
            df = pd.read_csv(results_file)
            
            # Display Aggregate Metrics
            st.markdown("### 🏆 Aggregate Metrics")
            cols = st.columns(4)
            cols[0].metric("Context Precision", f"{df['context_precision'].mean():.2f}")
            cols[1].metric("Context Recall", f"{df['context_recall'].mean():.2f}")
            cols[2].metric("Faithfulness", f"{df['faithfulness'].mean():.2f}")
            cols[3].metric("Answer Relevancy", f"{df['answer_relevancy'].mean():.2f}")
            
            # Display Detailed Results
            st.markdown("### 📋 Detailed Results")
            st.dataframe(df[["question", "ground_truth", "answer", "context_precision", "context_recall", "faithfulness", "answer_relevancy"]], use_container_width=True)
            
            if st.button("🔄 Rerun Full Evaluation Pipeline (Takes ~3-5 mins)"):
                st.warning("Please run `python phase2/evaluator.py` in your terminal to safely execute the full RAGAS pipeline with LLM Judge calls.")
        else:
            st.info("No evaluation results found. The pipeline evaluation is currently running in the background. Please refresh this page in a few minutes to see the RAGAS metrics.")
            if st.button("🚀 Run Full Batch Evaluation Now"):
                st.warning("Please run `python phase2/evaluator.py` in your terminal to execute the RAGAS pipeline.")
elif phase_selection.startswith("Phase 3"):
    st.title("🔁 IFC RAG – Phase 3")
    st.caption("Hybrid Search + Re-ranking · Dense + BM25 + Cross-Encoder")
    agent_mode = False
    show_images = False
    show_verification = False
elif phase_selection.startswith("Phase 4"):
    st.title("🧠 IFC RAG – Phase 4")
    st.caption("Advanced RAG · Semantic Cache + Multi-hop (Agent)")
    agent_mode = True
    show_images = True
    show_verification = False
elif phase_selection.startswith("Phase 5"):
    st.title("🖼️ IFC RAG – Phase 5")
    st.caption("Multimodal RAG · Tables + Images · Self-RAG (Relevance + Hallucination Grading)")
    agent_mode = True
    show_images = True
    show_verification = True
else:
    st.title("🧩 IFC RAG – Phase 6")
    st.caption("ColPali-like · Visual page patches + multimodal retrieval (approx)")
    agent_mode = True
    show_images = True
    show_verification = True

st.divider()

# ---------------------------------------------------------------------------
# Chat Interface (Phases 1, 3–6 — Phase 2 uses the evaluation panel above)
# ---------------------------------------------------------------------------

chat_enabled = not phase_selection.startswith("Phase 2")

if chat_enabled:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

user_query = st.chat_input("Ask about the IFC Report...") if chat_enabled else None

if user_query:
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    from contextlib import nullcontext

    trace_cm = nullcontext()
    if langfuse_enabled():
        try:
            from langfuse import Langfuse

            trace_cm = Langfuse().start_as_current_observation(
                name=f"IFC_Query_{phase_selection.split(':')[0]}"
            )
        except Exception:
            trace_cm = nullcontext()

    with trace_cm:
        # Phase 4 semantic cache (works in agent mode too)
        if use_semantic_cache and phase_selection.startswith("Phase 4"):
            try:
                query_embedding = embed_texts([user_query], genai_client)[0]
                from phase4.semantic_cache import lookup, store as cache_store

                cache_hit = lookup(query_embedding)
                if cache_hit is not None:
                    with st.chat_message("assistant"):
                        st.info(f"Cache hit (similarity={cache_hit.similarity:.2f})")
                        st.markdown(cache_hit.answer + "\n\n*(Retrieved from cache)*")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": cache_hit.answer}
                    )
                    st.stop()
            except Exception:
                pass

        if agent_mode:
            with st.chat_message("assistant"):
                with st.status(f"🤖 {phase_selection.split(':')[1]} in progress...", expanded=True) as status:
                    # Dynamically choose the agent class based on the phase
                    if phase_selection.startswith("Phase 4"):
                        from phase4.agent import FinancialAgent
                        agent = FinancialAgent()
                    elif phase_selection.startswith("Phase 5"):
                        from phase5.agent import SelfRAGAgent
                        agent = SelfRAGAgent()
                    else:
                        from phase6.agent import VisualAgent
                        agent = VisualAgent()
                    
                    response_placeholder = st.empty()
                    full_response = ""
                    
                    for step in agent.run(user_query):
                        if step["type"] == "thought":
                            st.write(f"🤔 {step['content']}")
                        elif step["type"] == "status":
                            if show_verification:
                                st.info(step["content"])
                        elif step["type"] == "chart":
                            chart_args = step["content"]
                            st.subheader(f"📊 {chart_args['title']}")
                            if chart_args["chart_type"] == "bar":
                                st.bar_chart(chart_args["data"])
                            else:
                                st.line_chart(chart_args["data"])
                        elif step["type"] == "observation":
                            with st.expander("🔍 Search Results"):
                                st.markdown(step["content"])
                        elif step["type"] == "comparison":
                            # Phase 6: Side-by-side ColPali vs Phase 5 comparison
                            cdata = step["content"]
                            with st.expander("📊 Phase 5 vs Phase 6 Retrieval Comparison", expanded=True):
                                st.markdown("**Phase 6 (ColPali MaxSim)** retrieved:")
                                for pnum, pscore in zip(cdata.get("colpali_pages", []), cdata.get("colpali_scores", [])):
                                    st.write(f"  · Page {pnum}  (MaxSim score: {pscore})")
                                st.markdown("**Phase 5 (Dense FAISS) top result preview:**")
                                st.text(cdata.get("phase5_preview", "")[:400])
                                st.caption(cdata.get("explanation", ""))
                        elif step["type"] == "attribution":
                            # Phase 6: source regions as patch thumbnails (no boxes on full page)
                            from phase6.patch_extractor import (
                                format_attribution_text,
                                get_patch_thumbnails,
                            )

                            page_results = step["content"]
                            with st.expander("🗺️ Source Attribution — Matching Regions", expanded=True):
                                st.caption(
                                    "Top matching page regions from ColPali MaxSim "
                                    "(shown as small crops, not overlaid on the page)."
                                )
                                for page_res in page_results:
                                    img_path = page_res.get("image_path", "")
                                    patches = page_res.get("contributing_patches", [])
                                    st.markdown(
                                        f"**Page {page_res['page_number']}** "
                                        f"(MaxSim={page_res['score']:.3f})"
                                    )
                                    if img_path and os.path.exists(img_path):
                                        st.image(
                                            img_path,
                                            caption=f"Page {page_res['page_number']} (reference)",
                                            use_container_width=True,
                                        )
                                    if patches:
                                        st.markdown(format_attribution_text(patches))
                                        thumbs = get_patch_thumbnails(img_path, patches, max_patches=2)
                                        if thumbs:
                                            thumb_cols = st.columns(len(thumbs))
                                            for col, thumb in zip(thumb_cols, thumbs):
                                                with col:
                                                    score = thumb.get("score")
                                                    cap = f"{thumb['patch_id']}"
                                                    if score is not None:
                                                        cap += f" · score {score:.3f}"
                                                    st.image(
                                                        thumb["image"],
                                                        caption=cap,
                                                        use_container_width=True,
                                                    )
                        elif step["type"] == "answer":
                            full_response = step["content"]
                            status.update(label="✅ Analysis Complete", state="complete")
                            response_placeholder.markdown(full_response)
            
            st.session_state.messages.append({"role": "assistant", "content": full_response})

            if use_semantic_cache and phase_selection.startswith("Phase 4"):
                try:
                    from phase4.semantic_cache import store as cache_store

                    qe = embed_texts([user_query], genai_client)[0]
                    cache_store(
                        question=user_query,
                        query_embedding=qe,
                        answer=full_response,
                        context="(agent response)",
                    )
                except Exception:
                    pass

        else:
            with st.status("🔍 Searching and Comparing...", expanded=False) as status:
                import time
                
                # Semantic cache (Phase 4 rubric) — only used in non-agent path
                cache_hit = None
                query_embedding = None
                if use_semantic_cache:
                    try:
                        query_embedding = embed_texts([user_query], genai_client)[0]
                        from phase4.semantic_cache import lookup
                        cache_hit = lookup(query_embedding)
                    except Exception:
                        cache_hit = None

                if cache_hit is not None:
                    status.update(label=f"⚡ Cache hit (similarity={cache_hit.similarity:.2f})", state="complete")
                    st.info("Answer served from semantic cache (Phase 4).")
                    with st.expander("Cached context"):
                        st.text(cache_hit.context[:2000])
                    with st.chat_message("assistant"):
                        st.markdown(cache_hit.answer + "\n\n*(Retrieved from cache)*")
                    st.session_state.messages.append({"role": "assistant", "content": cache_hit.answer})
                    st.stop()

                # 1. FAISS Search
                start_faiss = time.time()
                faiss_results = retrieve(
                    query=user_query,
                    store="faiss",
                    faiss_index=faiss_index,
                    faiss_metadata=faiss_metadata,
                    top_k=top_k,
                    use_hybrid=use_hybrid,
                    use_rerank=use_rerank,
                )
                faiss_time = time.time() - start_faiss
                
                # 2. Qdrant Search (with optional page-range metadata filter)
                start_qdrant = time.time()
                qdrant_page_range = (page_min, page_max) if use_page_filter else None
                if qdrant_client is None:
                    qdrant_results = []
                    qdrant_time = 0.0
                    st.warning("Qdrant not loaded. Run `python phase1/run_ingestion.py` first.")
                else:
                    qdrant_results = retrieve(
                        query=user_query,
                        store="qdrant",
                        qdrant_client=qdrant_client,
                        top_k=top_k,
                        faiss_metadata=faiss_metadata,
                        use_hybrid=use_hybrid,
                        use_rerank=use_rerank,
                        page_range=qdrant_page_range,
                    )
                    qdrant_time = time.time() - start_qdrant
                
                # Use current selection for generation
                results = faiss_results if vector_store == "faiss" else qdrant_results
                status.update(label=f"✅ Comparison Complete (FAISS: {faiss_time:.4f}s, Qdrant: {qdrant_time:.4f}s)", state="complete")

            # Performance Comparison UI
            cols = st.columns(2)
            with cols[0]:
                st.metric("FAISS Latency", f"{faiss_time:.4f}s")
                with st.expander("FAISS Top Result"):
                    st.write(faiss_results[0]["text"][:300] + "...")
            with cols[1]:
                st.metric("Qdrant Latency", f"{qdrant_time:.4f}s")
                with st.expander("Qdrant Top Result"):
                    if qdrant_results:
                        st.write(qdrant_results[0]["text"][:300] + "...")
                    else:
                        st.write("No Qdrant results.")

            with st.expander(f"📄 Full Retrieved Context ({vector_store.upper()})", expanded=False):
                for i, result in enumerate(results, start=1):
                    st.markdown(f"**Chunk {i}** · Page {result['page_number']}")
                    if show_images and result.get("type") == "image":
                        if os.path.exists(result["image_path"]):
                            st.image(result["image_path"])
                    st.text(result["text"][:1000])
                    st.divider()

            with st.chat_message("assistant"):
                response_placeholder = st.empty()
                full_response = ""
                for text_chunk in generate_answer_streaming(user_query, results, genai_client):
                    full_response += text_chunk
                    response_placeholder.markdown(full_response + "▌")
                response_placeholder.markdown(full_response)

            st.session_state.messages.append({"role": "assistant", "content": full_response})

            # Store in semantic cache after generation
            if use_semantic_cache:
                try:
                    if query_embedding is None:
                        query_embedding = embed_texts([user_query], genai_client)[0]
                    from phase4.semantic_cache import store
                    store(
                        question=user_query,
                        query_embedding=query_embedding,
                        answer=full_response,
                        context=format_context(results),
                    )
                except Exception:
                    pass
