Multimodal RAG System

This project is a complete, multimodal Retrieval-Augmented Generation (RAG) system capable of ingesting, understanding, and answering questions about text documents, PDFs (including scanned), and images. It features a hybrid search pipeline, a cross-encoder reranker, and conversational memory.

🚀 Core Features

This system implements all core assignment requirements and integrates several advanced bonus features to ensure high-quality, accurate responses.

Core Functionality

Multimodal Ingestion: Handles .txt, .pdf, .png, and .jpg files.

Robust PDF Processing: Successfully processes scanned (image-only) PDFs by performing full-page OCR, and also handles mixed-content PDFs by extracting both digital text and embedded images.

Cross-Modal Queries: Answers questions about text, images, or both (e.g., "Explain the bar chart on page 8").

✨ Bonus Features & Quality Enhancements

Hybrid Search: Implements a hybrid retrieval strategy, combining dense (semantic) vector search with sparse (keyword) search. This is crucial for finding specific terms like "Fig. 5" or "Table 2" that a pure semantic search might miss.

Reranking: Uses a powerful cross-encoder model (cross-encoder/ms-marco-MiniLM-L-6-v2) to rerank the hybrid search results. This ensures only the most accurate and relevant context is sent to the LLM, dramatically improving answer quality.

Gemini Vision Integration: For queries about images or charts, the system intelligently sends the image to the Gemini Vision API for analysis. This provides far more accuracy than standard OCR for complex diagrams.

Conversational Memory: The app supports follow-up questions. The chat history is maintained in the frontend and passed to the LLM, allowing for natural, multi-turn conversations.

Interactive Frontend: A complete, easy-to-use frontend built with Streamlit, featuring file uploads and tunable query parameters (top_k, threshold).

Unit Tests: Includes a pytest suite to validate the core API endpoints and the upload-to-query pipeline.

🎨 Architecture

The system is split into a frontend application and a backend API, which itself is highly modular.

Architecture Breakdown

Frontend (frontend/app.py): A Streamlit application that handles file uploads, user input (query, top_k, threshold), and chat history (st.session_state). It communicates with the FastAPI backend via HTTP requests.

Backend (src/api/main.py): A FastAPI server that orchestrates the entire RAG pipeline.

Data Ingestion (src/processors/):

Receives files from the API and calls the correct processor (text_processor.py, image_processor.py, pdf_processor.py).

The pdf_processor is the most advanced, handling digital text, embedded images, and full-page OCR for scanned documents.

All data is stored in two separate ChromaDB collections (text_documents and image_documents).

RAG Pipeline (src/api/routes/queries.py): This is the core logic:

Hybrid Search: text_retriever.py performs dense + sparse search.

Reranking: reranker.py re-scores the text candidates for accuracy.

Image Search: image_retriever.py performs a text-to-image search.

Smart Context Logic: The system intelligently analyzes the results to prioritize sending the correct image to the Vision API, even if retrieval is ambiguous.

LLM Generation: gemini.py uses the Gemini Vision API for images and the Gemini Text API (with history and reranked context) to generate the final answer.

🔨 Setup & Running the Project

1. Prerequisites

Python 3.10+

A .env file with your Gemini API key.

2. Setup Instructions

Clone the repository:

git clone <your-repo-url>
cd multimodal-rag


Create and activate a virtual environment:

python -m venv venv
source venv/bin/activate  # (or .\venv\Scripts\activate on Windows)


Install all dependencies:

pip install -r requirements.txt


Create your environment file:

Create a file named .env in the root directory (multimodal-rag/.env).

Add your Gemini API key to it:

GEMINI_API_KEY="your_api_key_here"


3. Running the Application

You need to run two processes in two separate terminals.

Terminal 1: Run the Backend (FastAPI):

uvicorn src.api.main:app --reload


The server will be running at http://127.0.0.1:8000

Terminal 2: Run the Frontend (Streamlit):

streamlit run frontend/app.py


The app will open in your browser at http://localhost:8501

4. Running the Unit Tests

To verify the installation and core logic, run the pytest suite from the root directory:

pytest


💭 How to Use: Sample Queries

This system is designed to answer questions based only on the documents you upload. Here are some examples based on the provided sample data.

Upload the Sample Files:

data/sample_texts/ml.txt

data/sample_pdfs/Image-based_Digital_Marketing.pdf

data/sample_images/images.jpeg (Types of Marketing diagram)

data/sample_images/sample_image2.jpg (Generative AI diagram)

Run these queries:

Query

Document(s) Used

Feature(s) Demonstrated

"What is Machine Learning?"

ml.txt

Hybrid Search: Finds the exact text definition.

"What are the types of marketing strategies?"

images.jpeg

Gemini Vision API: Reads the 10 types from the diagram that OCR misses.

"Explain the plot for Fig. 5"

Image-based_Digital_Marketing.pdf

Hybrid Search & Vision: Finds the "Fig. 5" keyword and sends the correct bar chart image to the Vision API.

"Describe the Generative AI Venn diagram"

sample_image2.jpg

Smart Context Logic: Uses the OCR text to find the correct image and sends it to Vision.

(Follow-up) "Tell me more about Deep Learning"

sample_image2.jpg

Conversational Memory: Understands the question relates to the previous "Generative AI" query.

"What does Table 2 show?"

Image-based_Digital_Marketing.pdf

Reranking & LLM Synthesis: Finds fragmented text from the PDF table and synthetically reconstructs it.

📚 API Documentation

POST /documents/upload

Uploads and processes a single document.

Request: multipart/form-data

file: The file (.txt, .pdf, .jpg, .png) to upload.

Success Response (200):

{
  "message": "Document 'Image-based_Digital_Marketing.pdf' processed and stored successfully.",
  "document_id": "c51ccafe-d433-4933-92b1-977ce67bd24d",
  "source": "Image-based_Digital_Marketing.pdf",
  "file_type": "pdf"
}


POST /query/

Asks a question to the RAG system.

Request: application/json

{
  "query": "What is this document about?",
  "top_k": 5,
  "threshold": 0.2,
  "history": [
    {
      "role": "user",
      "content": "What is the literature review about?"
    },
    {
      "role": "model",
      "content": "The literature review discusses..."
    }
  ]
}


Success Response (200):

{
  "query": "What is this document about?",
  "answer": "This document is about image-based digital marketing...",
  "sources": [
    {
      "id": "c51ccafe-d433-4933-92b1-977ce67bd24d_text_0",
      "content": "Abstract-An image represents millions of words...",
      "metadata": {
        "source": "Image-based_Digital_Marketing.pdf",
        "file_type": "pdf_text",
        "page_number": 2,
        "chunk_index": 0,
        "upload_timestamp": "2024-10-27T10:30:01.123Z"
      },
      "similarity": 0.0,
      "rerank_score": 12.345
    }
  ]
}