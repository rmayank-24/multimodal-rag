# src/models/schemas.py
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime

# --- Request Models ---

class ChatHistoryItem(BaseModel):
    """Model for a single item in the chat history."""
    role: str
    text: str

class QueryRequest(BaseModel):
    """Request model for the query endpoint."""
    query: str
    top_k: Optional[int] = 5
    threshold: Optional[float] = None
    history: List[ChatHistoryItem] = [] # History is received

# --- Response Models ---

class SourceMetadata(BaseModel):
    """Model for source metadata."""
    source: str
    file_type: str
    page_number: Optional[int] = None
    chunk_index: Optional[int] = None
    upload_timestamp: datetime

class RetrievedDocument(BaseModel):
    """Model for a single retrieved document chunk."""
    id: str
    content: str
    metadata: SourceMetadata
    similarity: float
    rerank_score: Optional[float] = None # Add rerank_score

class QueryResponse(BaseModel):
    """Response model for the query endpoint."""
    query: str
    answer: str
    sources: List[RetrievedDocument]
    # --- THIS IS THE FIX ---
    # History is now optional in the response, as the frontend already has it.
    history: Optional[List[ChatHistoryItem]] = None
    # --- END OF FIX ---

class DocumentInfo(BaseModel):
    """Model for information about a processed document."""
    id: str
    source: str
    file_type: str
    upload_timestamp: datetime
    content_type: str # e.g., 'text', 'image_embedding', 'extracted_text'

class DocumentListResponse(BaseModel):
    """Response model for the document list endpoint."""
    documents: List[DocumentInfo]
    count: int

class UploadResponse(BaseModel):
    """Response model for the upload endpoint."""
    message: str
    document_id: Optional[str] = None
    source: str
    file_type: str

