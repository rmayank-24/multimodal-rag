# Multimodal RAG System

A Retrieval-Augmented Generation system that can process and query multiple data formats including images, text documents, and PDFs with mixed content.

## Features

- Process and store plain text documents
- Process and store images (PNG, JPG, JPEG)
- Process and store PDFs with text, images, or both
- Extract meaningful information from images using OCR
- Support various query types including cross-modal queries
- RESTful API for document upload and querying

## Technology Stack

- **Backend**: FastAPI
- **Vector Database**: ChromaDB
- **Text Embeddings**: Sentence Transformers
- **Image Processing**: PaddleOCR, OpenCLIP
- **PDF Processing**: PyMuPDF
- **LLM**: Google Gemini API

## Setup Instructions

1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies: `pip install -r requirements.txt`
4. Set up environment variables: copy `.env.example` to `.env` and fill in your API keys
5. Run the application: `uvicorn src.api.main:app --reload`

## API Documentation

Once the application is running, you can access the API documentation at `http://localhost:8000/docs`.

## Project Structure
multimodal-rag/
├── src/
│ ├── api/ # API endpoints and middleware
│ ├── core/ # Core functionality (database, config, LLM)
│ ├── models/ # Data models
│ ├── processors/ # Document processors
│ ├── retrievers/ # Retrieval components
│ └── utils/ # Utility functions
├── tests/ # Test files
├── data/ # Sample data
├── frontend/ # Frontend components
└── requirements.txt # Python dependencies

## License

This project is licensed under the MIT License.