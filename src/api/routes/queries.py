import logging
import os
from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any
from datetime import datetime
from collections import defaultdict

from src.models.schemas import QueryRequest, QueryResponse, RetrievedDocument, SourceMetadata, ChatHistoryItem
from src.retrievers.text_retriever import text_retriever
from src.retrievers.image_retriever import image_retriever
from src.core.gemini import gemini_llm
from src.core.database import vector_db
from src.core.config import settings
from src.utils.embeddings import multimodal_embedder
# --- IMPORT THE NEW RERANKER ---
from src.core.reranker import reranker

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Accepts a query, performs hybrid retrieval, reranks results, 
    and generates an answer.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        # --- 1. Retrieve hybrid text candidates ---
        # This now returns a list of *candidates* from both dense and sparse search
        text_candidates = text_retriever.retrieve(
            request.query, 
            top_k=request.top_k, 
            threshold=request.threshold
        )
        logger.info(f"Hybrid search found {len(text_candidates)} text/OCR candidates for reranking.")
        
        # --- 2. RERANK TEXT CANDIDATES ---
        if text_candidates:
            top_k_text_results = reranker.rerank(
                request.query, 
                text_candidates, 
                top_k=request.top_k
            )
            logger.info(f"Reranking complete. Top {len(top_k_text_results)} text results selected.")
        else:
            top_k_text_results = []

        # --- 3. Retrieve relevant images (by text-to-image search) ---
        image_results = image_retriever.retrieve_by_text(
            request.query,
            top_k=request.top_k,
            threshold=request.threshold
        )
        logger.info(f"Retrieved {len(image_results)} image chunks.")
        
        # --- 4. Smart Context Logic (Handle OCR-only images) ---
        # This logic checks if our *best* text results are all just OCR from one image
        ocr_doc_id_prefix = None
        if top_k_text_results:
            first_meta = top_k_text_results[0]['metadata']
            if first_meta.get('file_type') in ('image_ocr_text', 'pdf_image_text'):
                ocr_doc_id_prefix = first_meta.get('doc_id_prefix')
        
        # If all top text results are from the same OCR'd image, 
        # and we *don't* have that image in our image_results, let's find it.
        if ocr_doc_id_prefix:
            all_from_same_ocr = all(
                doc['metadata'].get('doc_id_prefix') == ocr_doc_id_prefix for doc in top_k_text_results
            )
            image_already_found = any(
                img['metadata'].get('doc_id_prefix') == ocr_doc_id_prefix for img in image_results
            )

            if all_from_same_ocr and not image_already_found:
                logger.info(f"Top text results are all from OCR'd image {ocr_doc_id_prefix}. Fetching associated image.")
                # Fetch the associated image embedding doc
                image_doc = vector_db.get_by_metadata(
                    where={
                        "doc_id_prefix": ocr_doc_id_prefix,
                        "content_type": "image_embedding"
                    },
                    collection_type="image"
                )
                if image_doc['ids'] and image_doc['ids'][0]:
                    logger.info("Successfully fetched associated image for Vision API.")
                    # Manually construct the image_result
                    img_res = {
                        "id": image_doc['ids'][0][0],
                        "content": image_doc['documents'][0][0],
                        "metadata": image_doc['metadatas'][0][0],
                        "similarity": 1.0, # Give it a high score
                        "rerank_score": 10.0 # Give it a high score
                    }
                    # Add it to the list, it will be prioritized by Vision
                    image_results.insert(0, img_res)

        # --- 5. Combine and merge results (for LLM context) ---
        # This logic is for when OCR text is missing but we found the image
        if not top_k_text_results and image_results:
            logger.info(f"No text results found, but {len(image_results)} images found. Fetching OCR text from images...")
            doc_id_prefixes = {img['metadata'].get('doc_id_prefix') for img in image_results if img['metadata'].get('doc_id_prefix')}
            
            ocr_chunks_map = defaultdict(list)
            if doc_id_prefixes:
                for doc_id in doc_id_prefixes:
                    ocr_results = vector_db.get_by_metadata(
                        where={"doc_id_prefix": doc_id, "content_type": "extracted_text"},
                        collection_type="text"
                    )
                    if ocr_results['ids'] and ocr_results['ids'][0]:
                        for i in range(len(ocr_results['ids'][0])):
                            ocr_chunks_map[doc_id].append(ocr_results['documents'][0][i])
            
            if ocr_chunks_map:
                logger.info("Found OCR chunks for image-only results. Merging them.")
                # Create combined documents from the OCR chunks
                for doc_id, chunks in ocr_chunks_map.items():
                    combined_content = " ".join(chunks)
                    # Find the original image result to get its metadata
                    original_image = next((img for img in image_results if img['metadata'].get('doc_id_prefix') == doc_id), None)
                    if original_image:
                        top_k_text_results.append({
                            "id": f"{doc_id}_merged_ocr",
                            "content": combined_content,
                            "metadata": original_image['metadata'], # Use image metadata
                            "similarity": original_image['similarity'],
                            "rerank_score": original_image.get('rerank_score', 10.0) # Prioritize it
                        })
                # Re-sort by rerank_score (highest first)
                top_k_text_results.sort(key=lambda x: x.get('rerank_score', 0.0), reverse=True)

        # --- 6. Check if we have any results after fallbacks ---
        if not top_k_text_results and not image_results:
            return QueryResponse(
                query=request.query,
                answer="I could not find any relevant information to answer your question.",
                sources=[],
                history=request.history + [
                    ChatHistoryItem(role="model", text="I could not find any relevant information to answer your question.")
                ]
            )

        # --- 7. Generate answer using the LLM (with Vision API) ---
        use_vision = False
        if image_results:
            # New logic: Always try vision if a relevant image is found.
            logger.info(f"Relevant images found. Prioritizing Gemini Vision API.")
            use_vision = True
        
        llm_context = top_k_text_results
        
        if use_vision:
            logger.info(f"Attempting to analyze images with Gemini Vision (Timeout: {settings.gemini_vision_timeout}s)")
            vision_answers = []
            
            # Prioritize the image associated with the *best* text result if it exists
            sorted_images = sorted(image_results, key=lambda x: x.get('rerank_score', x['similarity']), reverse=True)

            for img_res in sorted_images[:2]: # Analyze top 2 images
                file_path = img_res['metadata'].get('file_path')
                if not file_path or not os.path.exists(file_path):
                    file_path = img_res['metadata'].get('individual_image_path')
                
                if file_path and os.path.exists(file_path):
                    try:
                        vision_answer = gemini_llm.analyze_image_with_vision(
                            image_path=file_path, 
                            query=request.query, 
                            timeout=settings.gemini_vision_timeout
                        )
                        if vision_answer:
                            vision_answers.append(f"Analysis of {img_res['metadata'].get('source', 'image')}: {vision_answer}")
                    except Exception as e:
                        logger.warning(f"Vision API call failed for {file_path}: {e}")
                        continue
                else:
                    logger.warning(f"Image file path not found for {img_res.get('id')}.")
            
            if vision_answers:
                # Add Vision API answers as high-priority context
                vision_context_doc = {
                    "content": "\n".join(vision_answers),
                    "metadata": {"source": "Gemini Vision Analysis", "file_type": "analysis"},
                    "similarity": 1.0,
                    "rerank_score": 100.0 # Max score
                }
                # Prepend to context list
                llm_context = [vision_context_doc] + llm_context

        # Generate the final answer
        answer = gemini_llm.generate_answer(
            query=request.query, 
            context=llm_context,
            history=request.history
        )
        
        # --- 8. Format the sources for the response ---
        formatted_sources = []
        seen_content_hashes = set()

        # Helper function to parse timestamp
        def parse_timestamp(ts_str):
            if isinstance(ts_str, datetime): return ts_str
            if isinstance(ts_str, str):
                try:
                    return datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
                except: pass
            return datetime.utcnow()
        
        # Combine all results (text and image) and sort by rerank_score
        all_results = top_k_text_results + image_results
        # Sort by rerank_score (highest first), fallback to similarity
        all_results.sort(key=lambda x: x.get('rerank_score', x.get('similarity', 0.0)), reverse=True)

        for res in all_results[:request.top_k]: # Final slice to top_k
            content_hash = hash(res['content'][:100])
            if content_hash in seen_content_hashes:
                continue
            seen_content_hashes.add(content_hash)
            
            # Skip Vision-only context doc
            if res['metadata'].get('source') == "Gemini Vision Analysis":
                continue

            timestamp_str = res['metadata'].get('upload_timestamp', datetime.utcnow().isoformat())
            metadata_dict = {
                "source": res['metadata'].get('source', 'Unknown'),
                "file_type": res['metadata'].get('file_type', 'Unknown'),
                "upload_timestamp": parse_timestamp(timestamp_str),
                "page_number": res['metadata'].get('page_number'),
                "chunk_index": res['metadata'].get('chunk_index'),
            }
            
            formatted_sources.append(RetrievedDocument(
                id=res['id'],
                content=res['content'],
                metadata=SourceMetadata(**metadata_dict),
                similarity=res.get('similarity', 0.0), # Use .get for safety
                rerank_score=res.get('rerank_score')  # Add the rerank score
            ))

        # Update history
        updated_history = request.history + [
            ChatHistoryItem(role="user", text=request.query),
            ChatHistoryItem(role="model", text=answer)
        ]

        return QueryResponse(
            query=request.query,
            answer=answer,
            sources=formatted_sources,
            history=updated_history
        )

    except Exception as e:
        logger.error(f"An error occurred during query processing: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal server error occurred.")

