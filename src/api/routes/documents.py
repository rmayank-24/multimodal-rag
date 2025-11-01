# src/api/routes/documents.py
import os
import uuid
import aiofiles
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
import chromadb # Import ChromaDB directly for the debug endpoint

from src.models.schemas import UploadResponse, DocumentListResponse, DocumentInfo
from src.processors.text_processor import text_processor
from src.processors.image_processor import image_processor
from src.processors.pdf_processor import pdf_processor
from src.core.database import vector_db
from src.core.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Uploads a document (text, image, or PDF), processes it, and stores it in the vector database.
    
    Note: Large PDFs with many images may take longer to process due to OCR and embedding generation.
    The processing happens synchronously, so large files may take 30-60 seconds.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")
    
    # Define allowed extensions
    TEXT_EXTENSIONS = {".txt", ".md"}
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    PDF_EXTENSIONS = {".pdf"}

    file_extension = os.path.splitext(file.filename)[1].lower()
    
    # Create a unique file path to save the uploaded file
    file_id = str(uuid.uuid4())
    upload_dir = "data/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, f"{file_id}_{file.filename}")

    try:
        # Asynchronously save the uploaded file
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        # Process the file based on its type
        success = False
        if file_extension in TEXT_EXTENSIONS:
            success = text_processor.process_and_store(file_path, source=file.filename)
        elif file_extension in IMAGE_EXTENSIONS:
            success = image_processor.process_and_store(file_path, source=file.filename)
        elif file_extension in PDF_EXTENSIONS:
            success = pdf_processor.process_and_store(file_path, source=file.filename)
        else:
            # Clean up the uploaded file if it's an unsupported type
            os.remove(file_path)
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {file_extension}. Allowed types are {TEXT_EXTENSIONS.union(IMAGE_EXTENSIONS).union(PDF_EXTENSIONS)}."
            )
        
        if success:
            return UploadResponse(
                message=f"Document '{file.filename}' processed and stored successfully.",
                document_id=file_id,
                source=file.filename,
                file_type=file_extension[1:] # Remove the dot
            )
        else:
            # Clean up the file if processing failed
            os.remove(file_path)
            raise HTTPException(status_code=500, detail="Failed to process the document.")

    except HTTPException as http_exc:
        # Re-raise HTTP exceptions (like our custom error for unsupported types)
        raise http_exc
    except Exception as e:
        # Catch any other unexpected errors
        logger.error(f"An unexpected error occurred during file upload: {e}")
        # Clean up the file if an unexpected error occurred
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail="An internal server error occurred.")

@router.get("/", response_model=DocumentListResponse)
async def list_documents():
    """
    Retrieves a list of all processed documents.
    """
    try:
        # Get stats to show something is working
        stats = vector_db.get_collection_stats()
        
        # Placeholder list - in a real app, you'd fetch actual metadata
        # For this assignment, we'll just return the stats as a message.
        # This endpoint is more for demonstration.
        
        return DocumentListResponse(
            documents=[],
            count=stats['text_collection']['document_count'] + stats['image_collection']['document_count']
        )
    except Exception as e:
        logger.error(f"An error occurred while listing documents: {e}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")

@router.get("/debug/collections", tags=["debug"])
async def debug_collections():
    """
    A debug endpoint to inspect the raw contents of the vector collections.
    Bypasses our wrapper to get a direct look at the database.
    """
    try:
        # Access the ChromaDB client directly from our singleton
        client = vector_db.client
        
        # Get the collections directly
        text_collection = client.get_collection(settings.chroma_text_collection_name)
        image_collection = client.get_collection(settings.chroma_image_collection_name)
        
        # Get counts directly from the collections
        text_count = text_collection.count()
        image_count = image_collection.count()
        
        # Prepare the response
        response = {
            "text_collection_sample": {
                "count": text_count,
                "documents": [],
                "metadatas": []
            },
            "image_collection_sample": {
                "count": image_count,
                "documents": [],
                "metadatas": []
            }
        }
        
        # Only query if the collection is not empty
        if text_count > 0:
            text_sample = text_collection.get(limit=5)
            response["text_collection_sample"] = {
                "count": len(text_sample['ids']),
                "documents": text_sample['documents'],
                "metadatas": text_sample['metadatas']
            }
        
        if image_count > 0:
            image_sample = image_collection.get(limit=5)
            response["image_collection_sample"] = {
                "count": len(image_sample['ids']),
                "documents": image_sample['documents'],
                "metadatas": image_sample['metadatas']
            }
        
        return response

    except Exception as e:
        logger.error(f"Error during direct debug collection inspection: {e}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")