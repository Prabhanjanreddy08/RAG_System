import streamlit as st
import requests
import json
import time
import os

# Page configuration
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📄",
    layout="wide"
)

# Base API URL
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# Sidebar
st.sidebar.title("🤖 RAG Document Assistant")
st.sidebar.write("Upload documents and ask questions grounded in your data!")
st.sidebar.info(f"Connected to API: `{API_BASE_URL}`")

# Initialize session state
if 'session_id' not in st.session_state:
    st.session_state.session_id = None

if 'doc_id' not in st.session_state:
    st.session_state.doc_id = None

if 'filename' not in st.session_state:
    st.session_state.filename = None

if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []

# Navigation tabs
tab1, tab2, tab3 = st.tabs(["📤 Upload Document", "💬 Chat with Document", "📊 System Analytics"])

# TAB 1: UPLOAD DOCUMENT
with tab1:
    st.header("Upload Document")
    st.write("Supported formats: **PDF, TXT, DOCX, CSV, JSON**")
    
    uploaded_file = st.file_uploader(
        "Choose a document",
        type=['pdf', 'txt', 'docx', 'csv', 'json'],
        help="Select a file to parse, chunk, and embed into the vector database."
    )
    
    if uploaded_file is not None:
        if st.button("Process & Ingest Document", type="primary"):
            with st.spinner("Uploading, chunking, and embedding document..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    response = requests.post(f"{API_BASE_URL}/upload-document", files=files)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.session_state.doc_id = result['doc_id']
                        st.session_state.filename = result['filename']
                        
                        # Create session for this document
                        session_response = requests.post(
                            f"{API_BASE_URL}/create-session",
                            params={"doc_id": result['doc_id']}
                        )
                        if session_response.status_code == 200:
                            st.session_state.session_id = session_response.json()['session_id']
                            st.session_state.conversation_history = []
                        
                        st.success(f"✅ Successfully ingested `{result['filename']}`!")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Document ID", result['doc_id'])
                        with col2:
                            st.metric("Chunks Created", result['chunks_created'])
                        with col3:
                            st.metric("Status", result['status'].capitalize())
                    else:
                        st.error(f"Upload failed: {response.text}")
                except Exception as e:
                    st.error(f"Could not connect to API server at `{API_BASE_URL}`: {e}")

# TAB 2: CHAT WITH DOCUMENT
with tab2:
    st.header("Chat with Your Document")
    
    if st.session_state.doc_id is None:
        st.info("👈 Please upload a document in the 'Upload Document' tab to start chatting.")
    else:
        st.markdown(f"**Active Document:** `{st.session_state.filename}` | **Document ID:** `{st.session_state.doc_id}` | **Session:** `{st.session_state.session_id}`")
        
        # Retrieval Settings
        with st.expander("⚙️ RAG Retrieval Settings", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                use_expansion = st.checkbox("Enable Query Expansion", value=False, help="Generates query variations to improve retrieval recall.")
            with col2:
                top_k = st.slider("Top K Chunks to Retrieve", 1, 10, 5)
        
        st.divider()
        
        # Render Chat History
        for message in st.session_state.conversation_history:
            if message['role'] == 'user':
                with st.chat_message("user"):
                    st.write(message['content'])
            else:
                with st.chat_message("assistant"):
                    st.write(message['content'])
                    if 'sources' in message and message['sources']:
                        with st.expander("📚 Retrieved Source Chunks"):
                            for source in message['sources']:
                                st.markdown(f"**Chunk {source['chunk_id']}** (Similarity: `{source['similarity']:.3f}`)")
                                st.caption(source['preview'])
        
        # User input
        query = st.chat_input("Ask a question about your document...")
        
        if query:
            # Add user message
            st.session_state.conversation_history.append({'role': 'user', 'content': query})
            with st.chat_message("user"):
                st.write(query)
            
            # Query backend API
            with st.spinner("Retrieving context & generating answer..."):
                start_time = time.time()
                try:
                    res = requests.post(
                        f"{API_BASE_URL}/query",
                        json={
                            "session_id": st.session_state.session_id,
                            "doc_id": st.session_state.doc_id,
                            "query": query,
                            "use_query_expansion": use_expansion,
                            "top_k": top_k
                        }
                    )
                    end_time = time.time()
                    
                    if res.status_code == 200:
                        result = res.json()
                        
                        # Add assistant response to state
                        st.session_state.conversation_history.append({
                            'role': 'assistant',
                            'content': result['response'],
                            'sources': result['sources']
                        })
                        
                        with st.chat_message("assistant"):
                            st.write(result['response'])
                            
                            if result['sources']:
                                with st.expander("📚 Retrieved Source Chunks"):
                                    for source in result['sources']:
                                        st.markdown(f"**Chunk {source['chunk_id']}** (Similarity: `{source['similarity']:.3f}`)")
                                        st.caption(source['preview'])
                            
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Retrieval Time", f"{result['retrieval_time']:.2f}s")
                            with col2:
                                st.metric("Generation Time", f"{result['generation_time']:.2f}s")
                            with col3:
                                st.metric("Confidence Score", f"{result['confidence']:.2%}")
                            with col4:
                                st.metric("Total Latency", f"{end_time - start_time:.2f}s")
                    else:
                        st.error(f"Error from API: {res.text}")
                except Exception as e:
                    st.error(f"Error querying backend: {e}")

# TAB 3: SYSTEM ANALYTICS
with tab3:
    st.header("System Analytics & Operational Metrics")
    
    if st.button("🔄 Refresh Metrics"):
        st.rerun()
        
    try:
        metrics_res = requests.get(f"{API_BASE_URL}/metrics")
        if metrics_res.status_code == 200:
            metrics = metrics_res.json()
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Queries Processed", metrics['total_queries'])
            with col2:
                st.metric("Query Success Rate", f"{metrics['success_rate']:.1%}")
            with col3:
                st.metric("Avg Retrieval Latency", f"{metrics['avg_retrieval_time']:.3f}s")
            with col4:
                st.metric("Avg Generation Latency", f"{metrics['avg_generation_time']:.3f}s")
            
            st.divider()
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Average Chunk Similarity", f"{metrics['avg_chunk_similarity']:.3f}")
            with col2:
                st.metric("Cumulative Execution Time", f"{metrics['total_time']:.2f}s")
        else:
            st.warning("Could not fetch metrics from API server.")
    except Exception as e:
        st.error(f"Error connecting to backend API metrics endpoint: {e}")

st.markdown("---")
st.caption("RAG Document Assistant — Built with FastAPI, Streamlit, LangChain, Sentence Transformers & PostgreSQL pgvector")
