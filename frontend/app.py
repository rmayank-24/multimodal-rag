# frontend/app.py
import streamlit as st
import httpx
import os

# --- Configuration ---
API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Multimodal RAG System", layout="wide") # Use wide layout
st.markdown("""
# Multimodal RAG System 
Load a document and ask questions about it.
""")

# --- Initialize session state for history ---
if "history" not in st.session_state:
    st.session_state.history = []
if "current_answer" not in st.session_state:
    st.session_state.current_answer = None
if "current_sources" not in st.session_state:
    st.session_state.current_sources = []

# --- Sidebar for Chat History (UPDATED) ---
with st.sidebar:
    st.header("Previous Queries")
    if st.button("Clear History"):
        st.session_state.history = []
        st.session_state.current_answer = None
        st.session_state.current_sources = []
        st.rerun()
    
    # --- ##### FIX 1: Get all but the last two items (the current Q&A) ##### ---
    history_to_display = st.session_state.history

    if not history_to_display:
        st.write("No previous queries.")
    else:
        # --- ##### FIX 2: Iterate in pairs (Q&A) using st.expander ##### ---
        # Iterate backwards to show newest first
        for i in range(len(history_to_display) - 2, -1, -2):
            user_item = history_to_display[i]
            model_item = history_to_display[i+1]
            
            # Use expander, show only user query as title (truncated)
            with st.expander(f"{user_item['content'][:75]}"):
                # Inside expander, use chat_message for nice formatting
                with st.chat_message("user"):
                    st.write(user_item["content"])
                with st.chat_message("model"):
                    st.write(model_item["content"])

# --- Main content area ---
def main():
    st.title("Multimodal RAG System")
    
    st.header("Upload a Document")
    uploaded_file = st.file_uploader("Choose a file", type=["txt", "pdf", "jpg", "jpeg", "png", "py"])
    
    if uploaded_file is not None:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        
        with st.spinner("Processing... This may take a minute for large PDFs with many images."):
            try:
                with httpx.Client(timeout=120.0) as client:
                    response = client.post(f"{API_BASE_URL}/documents/upload", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"✅ Uploaded: {result['source']}")
                else:
                    st.error(f"Upload failed. Server said: {response.text}")
            
            except httpx.ConnectError as e:
                st.error(f"Connection Error: Could not connect to API at {API_BASE_URL}. Is the backend running?")
            except Exception as e:
                st.error(f"An unknown error occurred: {e}")

    st.divider()

    st.header("Ask a Question")
    query = st.text_area("Enter your question...", height=100, placeholder="What is Deep Learning?", key="query_input")
    
    col1, col2 = st.columns(2)
    with col1:
        top_k = st.slider("Top K Sources", min_value=1, max_value=10, value=5,
                            help="The maximum number of sources to retrieve.")
    with col2:
        threshold = st.slider("Similarity Threshold", min_value=0.0, max_value=1.0, value=0.2, step=0.05,
                              help="The minimum similarity score for a source to be considered relevant. Lower this if you get 'no results'.")

    ask_button = st.button("Ask")

    if ask_button:
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                try:
                    # --- Get history and build payload ---
                    # We send the *entire* history for context
                    history_payload = st.session_state.history
                    
                    payload = {
                        "query": query,
                        "top_k": top_k,
                        "threshold": threshold,
                        "history": history_payload
                    }
                    
                    with httpx.Client(timeout=60.0) as client:
                        response = client.post(f"{API_BASE_URL}/query/", json=payload)
                    
                    if response.status_code == 200:
                        result = response.json()
                        answer = result['answer']
                        sources = result['sources']

                        # --- Update session state history ---
                        st.session_state.history.append({"role": "user", "content": query})
                        st.session_state.history.append({"role": "model", "content": answer})
                        
                        # --- Store *current* answer separately for display ---
                        st.session_state.current_answer = answer
                        st.session_state.current_sources = sources
                        
                        # Rerun to update sidebar and clear main area
                        st.rerun()
                        
                    else:
                        st.error(f"Query failed. Server said: {response.text}")

                except httpx.ConnectError as e:
                    st.error(f"Connection Error: Could not connect to API at {API_BASE_URL}. Is the backend running?")
                except Exception as e:
                    st.error(f"An unknown error occurred: {e}")

    # --- ##### NEW: Display logic for current answer ##### ---
    # This section now displays the *last* answer from session state
    if st.session_state.current_answer:
        st.subheader("Answer")
        st.write(st.session_state.current_answer)
        
        st.subheader("Sources")
        if st.session_state.current_sources:
            for source in st.session_state.current_sources:
                st.write(f"**Source:** {source['metadata']['source']} (Page {source['metadata'].get('page_number', 'N/A')})")
                st.write(f"**Similarity:** {source['similarity']:.4f}")
                st.write(f"**Content:** {source['content'][:200]}...")
                st.write("---")
        else:
            st.write("No sources found.")

if __name__ == "__main__":
    main()

