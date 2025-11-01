from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime

# --- Request Models ---

class ChatHistoryItem(BaseModel):
    """Model for a single item in the chat history."""
    role: str  # "user" or "model"
    text: str

class QueryRequest(BaseModel):
    """Request model for the query endpoint."""
    query: str
    top_k: Optional[int] = 5
    threshold: Optional[float] = 0.1 # Default to a lower threshold
    history: Optional[List[ChatHistoryItem]] = []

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
    similarity: float # This is the original dense embedding similarity
    rerank_score: Optional[float] = None # <-- ADDED: The new, more accurate score

class QueryResponse(BaseModel):
    """Response model for the query endpoint."""
    query: str
    answer: str
    sources: List[RetrievedDocument]
    history: List[ChatHistoryItem] # Pass the history back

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

