# src/processors/text_processor.py
import os
import uuid
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
# import re <-- No longer needed

from src.core.database import vector_db
from src.core.config import settings
from src.utils.embeddings import text_embedder
from langchain_text_splitters import RecursiveCharacterTextSplitter
 # <-- UPDATED IMPORT

logger = logging.getLogger(__name__)

class TextProcessor:
    """Processes text documents and stores them in the vector database."""

    def __init__(self):
        """Initialize the text processor."""
        # self.chunk_size = settings.chunk_size <-- Handled by splitter
        # self.chunk_overlap = settings.chunk_overlap <-- Handled by splitter
        
        # --- NEW: Initialize LangChain's splitter ---
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""] # Good defaults
        )

    # --- UPDATED CHUNKING LOGIC ---
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into chunks using LangChain's robust splitter."""
        if not text:
            return []
        
        # This one line replaces our entire complex/buggy function
        chunks = self.text_splitter.split_text(text)
        
        logger.info(f"Chunked text into {len(chunks)} chunks using LangChain.")
        return chunks

    def process_and_store(
        self, 
        file_path: str, 
        source: Optional[str] = None
    ) -> bool:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text_content = f.read()
            
            if not text_content.strip():
                logger.warning(f"File {file_path} is empty. Skipping.")
                return False

            doc_id_prefix = str(uuid.uuid4())
            chunks = self._chunk_text(text_content) # <-- This now calls our new function
            embeddings = text_embedder.embed(chunks)
            
            metadatas = []
            ids = []
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_id_prefix}_chunk_{i}"
                ids.append(chunk_id)
                
                metadata = {
                    "source": source or os.path.basename(file_path),
                    "file_type": "text",
                    "upload_timestamp": datetime.utcnow().isoformat(),
                    "chunk_index": i,
                    "doc_id_prefix": doc_id_prefix
                }
                metadatas.append(metadata)
            
            success = vector_db.add_documents(
                ids=ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=metadatas,
                collection_type="text"
            )
            
            if success:
                logger.info(f"Successfully processed and stored text from {file_path}")
            return success

        except Exception as e:
            logger.error(f"Error processing text file {file_path}: {e}")
            return False

# Create a singleton instance
text_processor = TextProcessor()




