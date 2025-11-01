import streamlit as st
import httpx
import os
from typing import List, Dict, Any

# --- Configuration ---
API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Multimodal RAG System", layout="wide")

# --- (FIX) Removed the buggy st.Model class ---

# --- Initialize Session State ---
if "history" not in st.session_state:
    # (FIX) Use a standard list of dictionaries
    st.session_state.history: List[Dict[str, str]] = []
if "query_input" not in st.session_state:
    st.session_state.query_input: str = ""
if "sources" not in st.session_state:
    st.session_state.sources: List[Dict[str, Any]] = []

# --- Helper function to clear query ---
def clear_query():
    st.session_state.query_input = ""

# --- Sidebar for Chat History ---
with st.sidebar:
    st.title("Chat History")
    
    if st.button("Clear History"):
        st.session_state.history = []
        st.session_state.sources = []
        clear_query()
        st.rerun()

    # Display history from newest to oldest
    # --- (FIX) Use 'text' key instead of 'content' ---
    for item in reversed(st.session_state.history):
        with st.expander(f"{item['role'].capitalize()}: {item['text'][:50]}..."):
            st.markdown(item["text"])

# --- Main Page ---
st.title("Multimodal RAG System")
st.markdown("Upload documents (text, PDF, images) and ask questions.")

# --- Upload Section ---
with st.expander("Upload a Document", expanded=True):
    uploaded_file = st.file_uploader(
        "Choose a file", 
        type=["txt", "pdf", "jpg", "jpeg", "png", "py"],
        key="file_uploader"
    )
    
    if uploaded_file is not None:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        
        with st.spinner("Processing... This may take a minute for large files."):
            try:
                with httpx.Client(timeout=120.0) as client:
                    response = client.post(f"{API_BASE_URL}/documents/upload", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"✅ Uploaded & Processed: {result['source']}")
                else:
                    st.error(f"Upload failed. Server said: {response.text}")
            
            except httpx.ConnectError:
                st.error(f"Connection Error: Could not connect to API at {API_BASE_URL}. Is the backend running?")
            except Exception as e:
                st.error(f"An unknown error occurred: {e}")

st.divider()

# --- Query Section ---
st.header("Ask a Question")

# Sliders for retrieval parameters
col1, col2 = st.columns(2)
with col1:
    top_k = st.slider("Top K Results", min_value=1, max_value=10, value=5,
                      help="Number of document chunks to retrieve.")
with col2:
    threshold = st.slider("Similarity Threshold", min_value=0.0, max_value=1.0, value=0.2,
                          help="Minimum similarity for a chunk to be considered.")

# Use a form to group the text_area and button.
with st.form(key="query_form"):
    query = st.text_area(
        "Enter your question...", 
        key="query_input", 
        height=100, 
        placeholder="What is ML? / Explain the chart in 'image.png'"
    )
    
    ask_button = st.form_submit_button("Ask")

if ask_button and query:
    with st.spinner("Thinking... (This may take a moment for Vision API calls)"):
        try:
            # Prepare request
            history_payload = [item for item in st.session_state.history]
            request_data = {
                "query": query,
                "top_k": top_k,
                "threshold": threshold,
                "history": history_payload
            }

            with httpx.Client(timeout=60.0) as client:
                response = client.post(f"{API_BASE_URL}/query/", json=request_data)
            
            if response.status_code == 200:
                result = response.json()
                
                # Add to history
                # --- (FIX) Use 'text' key instead of 'content' ---
                st.session_state.history.append({"role": "user", "text": query})
                st.session_state.history.append({"role": "model", "text": result['answer']})
                # (FIX) Also store the sources
                st.session_state.sources = result.get("sources", [])
                
                # Force a rerun to clear the input box and update UI
                st.rerun()

            else:
                st.error(f"Query failed. Server said: {response.text}")

        except httpx.ConnectError:
            st.error(f"Connection Error: Could not connect to API at {API_BASE_URL}. Is the backend running?")
        except Exception as e:
            st.error(f"An unknown error occurred: {e}")

# --- Display Current Answer & Sources ---
# This block is now separate from the button logic.
if st.session_state.history:
    last_item = st.session_state.history[-1]
    if last_item["role"] == "model":
        st.subheader("Answer")
        # --- (FIX) Use 'text' key instead of 'content' ---
        st.markdown(last_item["text"])
        
        # (FIX) Display sources from session state
        st.subheader("Sources")
        if st.session_state.sources:
            for source in st.session_state.sources:
                with st.expander(f"Source: {source['metadata']['source']} (Page: {source['metadata'].get('page_number', 'N/A')}) | Score: {source.get('rerank_score', 0.0):.4f}"):
                    st.markdown(f"**Content:** {source['content'][:250]}...")
                    st.json(source['metadata'])
        else:
            st.write("No sources found for this answer.")

