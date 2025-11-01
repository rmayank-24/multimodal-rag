# src/processors/pdf_processor.py
import os
import uuid
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import fitz  # PyMuPDF
import io
import tempfile

from src.core.database import vector_db
from src.core.config import settings
from src.utils.embeddings import text_embedder, image_embedder
# --- Import our UPDATED ImageProcessor ---
from src.processors.image_processor import image_processor 
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

class PDFProcessor:
    """Processes PDF documents and stores them in the vector database."""

    def __init__(self):
        """Initialize the PDF processor."""
        # --- Use the image_processor instance ---
        self.image_processor = image_processor

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""] 
        )

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into chunks using LangChain's robust splitter."""
        if not text:
            return []
        chunks = self.text_splitter.split_text(text)
        logger.info(f"Chunked text into {len(chunks)} chunks using LangChain.")
        return chunks

    def process_and_store(
        self, 
        file_path: str, 
        source: Optional[str] = None
    ) -> bool:
        try:
            doc = fitz.open(file_path)
            doc_id_prefix = str(uuid.uuid4())
            source_name = source or os.path.basename(file_path)
            
            all_text_chunks = []
            all_text_metadatas = []
            all_image_embeddings = []
            all_image_metadatas = []

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                
                # --- 1. RENDER FULL PAGE IMAGE ---
                # We do this first, as it's needed for both Vision API and OCR fallback
                page_image_path = None
                try:
                    pdf_images_dir = "data/uploads/pdf_images"
                    os.makedirs(pdf_images_dir, exist_ok=True)
                    page_image_path = os.path.join(pdf_images_dir, f"{doc_id_prefix}_page_{page_num + 1}.png")
                    # Use 2x zoom for better OCR and Vision quality
                    page_pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  
                    page_pix.save(page_image_path)
                    page_pix = None
                    logger.info(f"Saved page {page_num + 1} image to {page_image_path}")
                except Exception as e:
                    logger.warning(f"Failed to save page {page_num + 1} as image: {e}")

                # --- 2. EXTRACT TEXT (with Scanned Page Fallback) ---
                page_text = page.get_text()
                
                # --- ##### THIS IS THE KEY METHODOLOGY FIX ##### ---
                if not page_text.strip() and page_image_path:
                    logger.warning(f"Page {page_num + 1} has no digital text. Attempting full-page OCR...")
                    # Use our image_processor's OCR function on the full-page render
                    page_text = self.image_processor._extract_text_from_image(page_image_path)
                    
                    if page_text:
                        logger.info(f"Successfully extracted text from scanned page {page_num + 1}.")
                    else:
                         logger.warning(f"Full-page OCR failed for page {page_num + 1}.")
                # --- ##### END OF FIX ##### ---

                if page_text.strip():
                    chunks = self._chunk_text(page_text)
                    for i, chunk in enumerate(chunks):
                        all_text_chunks.append(chunk)
                        metadata = {
                            "source": source_name,
                            "file_type": "pdf_text", # This is fine, it's text *from* a PDF
                            "upload_timestamp": datetime.utcnow().isoformat(),
                            "doc_id_prefix": doc_id_prefix,
                            "page_number": page_num + 1,
                            "chunk_index": i,
                            "content_type": "text_chunk"
                        }
                        all_text_metadatas.append(metadata)

                # --- 3. Extract and store EMBEDDED IMAGES ---
                image_list = page.get_images(full=True)
                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    pix = fitz.Pixmap(doc, xref)
                    
                    if pix.n - pix.alpha < 4:
                        img_data = pix.tobytes("png")
                        
                        pdf_images_dir = "data/uploads/pdf_images"
                        os.makedirs(pdf_images_dir, exist_ok=True)
                        image_path = os.path.join(pdf_images_dir, f"{doc_id_prefix}_p{page_num+1}_img{img_index}.png")
                        
                        with open(image_path, 'wb') as img_file:
                            img_file.write(img_data)
                        
                        # Use page image path (better for charts) if available, else individual image
                        vision_image_path = page_image_path if page_image_path and os.path.exists(page_image_path) else image_path
                        
                        # --- Store IMAGE EMBEDDING in image_collection ---
                        embedding = image_embedder.embed([image_path])
                        if embedding:
                            all_image_embeddings.append(embedding[0])
                            metadata = {
                                "source": source_name,
                                "file_type": "pdf_image",
                                "upload_timestamp": datetime.utcnow().isoformat(),
                                "doc_id_prefix": doc_id_prefix,
                                "page_number": page_num + 1,
                                "image_index": img_index,
                                "content_type": "image_embedding",
                                "file_path": vision_image_path,
                                "individual_image_path": image_path
                            }
                            all_image_metadatas.append(metadata)
                        
                        # --- Store OCR TEXT from embedded image in text_collection ---
                        ocr_text = self.image_processor._extract_text_from_image(image_path)
                        if ocr_text.strip():
                            ocr_embedding = text_embedder.embed([ocr_text])
                            if ocr_embedding:
                                ocr_metadata = {
                                    "source": source_name,
                                    "file_type": "pdf_image_text",
                                    "upload_timestamp": datetime.utcnow().isoformat(),
                                    "doc_id_prefix": doc_id_prefix,
                                    "page_number": page_num + 1,
                                    "image_index": img_index,
                                    "content_type": "extracted_text"
                                }
                                vector_db.add_documents(
                                    ids=[f"{doc_id_prefix}_p{page_num+1}_img{img_index}_ocr"],
                                    embeddings=ocr_embedding,
                                    documents=[ocr_text],
                                    metadatas=[ocr_metadata],
                                    collection_type="text"
                                )
                    pix = None

            # --- 4. Batch-add all TEXT chunks to the text collection ---
            text_success = True
            if all_text_chunks:
                text_embeddings = text_embedder.embed(all_text_chunks)
                text_ids = [f"{doc_id_prefix}_text_{i}" for i in range(len(all_text_chunks))]
                text_success = vector_db.add_documents(
                    ids=text_ids,
                    embeddings=text_embeddings,
                    documents=all_text_chunks,
                    metadatas=all_text_metadatas,
                    collection_type="text"
                )

            # --- 5. Batch-add all IMAGE embeddings to the image collection ---
            image_success = True
            if all_image_embeddings:
                image_ids = [f"{doc_id_prefix}_img_{i}" for i in range(len(all_image_embeddings))]
                image_success = vector_db.add_documents(
                    ids=image_ids,
                    embeddings=all_image_embeddings,
                    documents=[f"Image from {source_name}"] * len(all_image_embeddings),
                    metadatas=all_image_metadatas,
                    collection_type="image"
                )

            if text_success and image_success:
                logger.info(f"Successfully processed and stored PDF from {file_path}")
                return True
            else:
                logger.error(f"Failed to store one or more documents for {file_path}")
                return False

        except Exception as e:
            logger.error(f"Error processing PDF file {file_path}: {e}", exc_info=True)
            return False

# Create a singleton instance
pdf_processor = PDFProcessor()