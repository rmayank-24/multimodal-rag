import logging
import os
from fastapi import APIRouter, HTTPException
from typing import List
from datetime import datetime, UTC # Import UTC

from src.models.schemas import QueryRequest, QueryResponse, RetrievedDocument, SourceMetadata, ChatHistoryItem
from src.retrievers.text_retriever import text_retriever
from src.retrievers.image_retriever import image_retriever
from src.core.gemini import gemini_llm
from src.core.database import vector_db
from src.core.config import settings
from src.core.reranker import reranker # Import the reranker
from src.utils.embeddings import multimodal_embedder

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Accepts a query, retrieves relevant document chunks, and generates an answer.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        # --- 1. Hybrid Text Retrieval (Dense + Sparse) ---
        # This is now a list of candidates for reranking
        text_candidates = text_retriever.retrieve(
            request.query, 
            top_k=request.top_k * 5, # Get 5x candidates for reranking
            threshold=request.threshold
        )
        logger.info(f"Hybrid search found {len(text_candidates)} text/OCR candidates for reranking.")
        
        # --- 2. Reranking ---
        # Rerank the text candidates to get the *actual* top_k
        top_k_text_results = reranker.rerank(
            request.query, 
            text_candidates, 
            top_k=request.top_k
        )
        logger.info(f"Reranking complete. Top {len(top_k_text_results)} text results selected.")
        
        # --- 3. Image Retrieval (Text-to-Image) ---
        image_results = image_retriever.retrieve_by_text(
            request.query,
            top_k=request.top_k,
            threshold=request.threshold
        )
        logger.info(f"Retrieved {len(image_results)} image chunks.")
        
        # --- 4. Smart Context Logic (Handle OCR-heavy queries) ---
        # If all top text results come from the OCR of a *single* image,
        # we should prioritize *that* image, not the image_retriever's results.
        if top_k_text_results:
            first_doc_id = top_k_text_results[0]['metadata'].get('doc_id_prefix')
            is_from_single_ocr = all(
                res['metadata'].get('doc_id_prefix') == first_doc_id and 
                res['metadata'].get('file_type') in ('image_ocr_text', 'pdf_image_text')
                for res in top_k_text_results
            )
            
            if is_from_single_ocr:
                logger.info(f"Query seems to be about a single image ({first_doc_id}). Fetching that image directly.")
                # Find the 'file_path' from the first chunk's metadata
                file_path_from_ocr = top_k_text_results[0]['metadata'].get('file_path')
                
                if file_path_from_ocr:
                    # Create a new, high-priority image result
                    ocr_image_doc = {
                        "id": f"img_{first_doc_id}",
                        "content": "Image related to OCR text",
                        "metadata": {"file_path": file_path_from_ocr, "source": top_k_text_results[0]['metadata'].get('source')},
                        "similarity": 1.0 # Force high priority
                    }
                    # Prepend this as the *only* image to use
                    image_results = [ocr_image_doc] + image_results
                
        # --- 5. Combine and merge contexts for LLM ---
        llm_context = top_k_text_results.copy()
        
        # --- 6. Vision API Logic ---
        # If we have relevant images, try to analyze them with Gemini Vision
        vision_answers = []
        if image_results:
            logger.info("Relevant images found. Prioritizing Gemini Vision API.")
            logger.info(f"Attempting to analyze images with Gemini Vision (Timeout: {settings.gemini_vision_timeout}s)")
            
            seen_vision_paths = set()
            for img_res in image_results[:2]: # Limit to top 2 images
                file_path = img_res['metadata'].get('file_path')
                
                # Try fallback paths
                if not file_path or not os.path.exists(file_path):
                    file_path = img_res['metadata'].get('individual_image_path')
                
                if file_path and os.path.exists(file_path) and file_path not in seen_vision_paths:
                    try:
                        seen_vision_paths.add(file_path)
                        # --- THIS IS THE FIX ---
                        # Removed the 'timeout' argument
                        vision_answer = gemini_llm.analyze_image_with_vision(
                            file_path, 
                            request.query
                        )
                        # --- END OF FIX ---
                        
                        if vision_answer:
                            vision_answers.append({
                                "content": vision_answer,
                                "metadata": {"source": f"Gemini Vision Analysis ({os.path.basename(file_path)})", "page_number": img_res['metadata'].get('page_number')},
                                "rerank_score": 99.0 # Give vision answers top priority
                            })
                    except Exception as e:
                        logger.warning(f"Vision API call failed for {file_path}: {e}")
                        continue
                else:
                    logger.warning(f"Image file path not found or doesn't exist: {file_path}")

        # --- 7. Build Final Context ---
        if vision_answers:
            # Prepend Vision answers to the context
            llm_context = vision_answers + llm_context
            # Re-sort by score (to keep vision on top) and trim
            llm_context.sort(key=lambda x: x.get('rerank_score', 0.0), reverse=True)
            llm_context = llm_context[:request.top_k]

        if not llm_context:
            return QueryResponse(
                query=request.query,
                answer="I could not find any relevant information to answer your question.",
                sources=[]
            )

        # --- 8. Generate Final Answer ---
        answer = gemini_llm.generate_answer(
            query=request.query,
            context=llm_context,
            history=request.history
        )
        
        # --- 9. Format Sources for Response ---
        formatted_sources = []
        seen_content = set()
        
        # Helper function to parse timestamp
        def parse_timestamp(ts_str):
            """Parse ISO format timestamp string to datetime object."""
            if isinstance(ts_str, datetime):
                return ts_str
            if isinstance(ts_str, str):
                try:
                    # Use datetime.fromisoformat and ensure it's offset-aware
                    ts = datetime.fromisoformat(ts_str)
                    if ts.tzinfo is None:
                        return ts.replace(tzinfo=UTC)
                    return ts
                except ValueError:
                    # Fallback for non-iso formats
                    return datetime.now(UTC)
            return datetime.now(UTC)
        
        for res in llm_context:
            # Skip duplicates based on content
            content_hash = hash(res['content'][:100])
            if content_hash in seen_content:
                continue
            seen_content.add(content_hash)
            
            # Manually construct metadata to avoid validation errors
            # Use .get() to avoid errors on vision-generated metadata
            timestamp_str = res['metadata'].get('upload_timestamp', datetime.now(UTC).isoformat())
            
            metadata_dict = {
                "source": res['metadata'].get('source', 'Unknown'),
                "file_type": res['metadata'].get('file_type', 'analysis'),
                "upload_timestamp": parse_timestamp(timestamp_str),
                "page_number": res['metadata'].get('page_number'),
                "chunk_index": res['metadata'].get('chunk_index'),
            }
            
            formatted_sources.append(RetrievedDocument(
                id=res.get('id', 'vision-result'),
                content=res['content'],
                metadata=SourceMetadata(**metadata_dict),
                similarity=res.get('similarity', 0.0), # Add default
                rerank_score=res.get('rerank_score')
            ))

        return QueryResponse(
            query=request.query,
            answer=answer,
            sources=formatted_sources
        )

    except Exception as e:
        logger.error(f"An error occurred during query processing: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal server error occurred.")

