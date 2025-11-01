# src/processors/image_processor.py
import os
import uuid
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from PIL import Image
import easyocr
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.database import vector_db
from src.core.config import settings
from src.utils.embeddings import image_embedder, text_embedder

logger = logging.getLogger(__name__)

class ImageProcessor:
    """Processes image documents and stores them in the vector database."""

    def __init__(self):
        """Initialize the image processor."""
        try:
            self.ocr = easyocr.Reader(['en'])
            logger.info("EasyOCR initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            self.ocr = None
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
        )

    def _is_valid_text(self, text: str) -> bool:
        """Check if the extracted text is valid and not just garbage."""
        if not text:
            return False
        alphanumeric_count = len(re.sub(r'[^a-zA-Z0-9]', '', text))
        return alphanumeric_count >= 3

    def _extract_text_from_image(self, image_path: str) -> str:
        if not self.ocr:
            logger.warning("OCR is not available. Skipping text extraction.")
            return ""
            
        try:
            results = self.ocr.readtext(image_path)
            extracted_texts = []
            for (bbox, text, confidence) in results:
                if confidence > 0.5: 
                    extracted_texts.append(text)
            
            text = " ".join(extracted_texts)
            
            if self._is_valid_text(text):
                logger.info(f"Successfully extracted valid text from {image_path}: '{text[:50]}...'")
                return text
            else:
                logger.warning(f"OCR on {image_path} produced invalid or empty text. Skipping text storage.")
                return ""

        except Exception as e:
            logger.error(f"Error extracting text from image {image_path}: {e}")
            return ""

    def process_and_store(
        self, 
        file_path: str, 
        source: Optional[str] = None
    ) -> bool:
        try:
            doc_id = str(uuid.uuid4())
            source_name = source or os.path.basename(file_path)
            
            # --- 1. Process and store the IMAGE EMBEDDING ---
            image_embedding = image_embedder.embed([file_path])
            
            if not image_embedding:
                logger.error(f"Failed to generate image embedding for {file_path}")
                return False
            
            image_metadata = {
                "source": source_name,
                "file_type": "image",
                "upload_timestamp": datetime.utcnow().isoformat(),
                "doc_id_prefix": doc_id, # Use a consistent ID
                "content_type": "image_embedding",
                "file_path": file_path  # Store the full path for Gemini Vision access
            }
            
            success_image = vector_db.add_documents(
                ids=[f"{doc_id}_image"],
                embeddings=image_embedding,
                documents=[f"Image file: {source_name}"],
                metadatas=[image_metadata],
                collection_type="image" # Store in IMAGE collection
            )
            
            # --- 2. Process and store the EXTRACTED TEXT ---
            extracted_text = self._extract_text_from_image(file_path)
            success_text = True
            
            if extracted_text.strip():
                # --- APPLY CHUNKING ---
                chunks = self.text_splitter.split_text(extracted_text)
                
                if not chunks:
                    logger.warning(f"Text extraction for {file_path} resulted in no chunks. Skipping text storage.")
                    return success_image

                text_embeddings = text_embedder.embed(chunks)
                
                text_metadatas = []
                ids = []
                for i, chunk in enumerate(chunks):
                    chunk_id = f"{doc_id}_text_chunk_{i}"
                    ids.append(chunk_id)
                    metadata = {
                        "source": source_name,
                        "file_type": "image_ocr_text",
                        "upload_timestamp": datetime.utcnow().isoformat(),
                        "doc_id_prefix": doc_id,
                        "content_type": "extracted_text",
                        "chunk_index": i
                    }
                    text_metadatas.append(metadata)

                success_text = vector_db.add_documents(
                    ids=ids,
                    embeddings=text_embeddings,
                    documents=chunks,
                    metadatas=text_metadatas,
                    collection_type="text" # <-- STORE IN TEXT COLLECTION
                )
            
            if success_image and success_text:
                logger.info(f"Successfully processed and stored image (and its text chunks) from {file_path}")
                return True
            else:
                logger.error(f"Failed to store one or more documents for {file_path}")
                return False

        except Exception as e:
            logger.error(f"Error processing image file {file_path}: {e}")
            return False

# Create a singleton instance
image_processor = ImageProcessor()

