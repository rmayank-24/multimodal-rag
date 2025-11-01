# src/retrievers/image_retriever.py
import logging
from typing import List, Dict, Any, Optional

from src.core.database import vector_db
from src.core.config import settings
from src.utils.embeddings import image_embedder, multimodal_embedder

logger = logging.getLogger(__name__)

class ImageRetriever:
    """Retrieves relevant images from the vector database."""

    def __init__(self):
        """Initialize the image retriever."""
        self.top_k = settings.top_k
        self.similarity_threshold = settings.similarity_threshold
        self.cross_modal_threshold = settings.cross_modal_similarity_threshold

    def retrieve_by_text(
        self, 
        query: str, 
        top_k: Optional[int] = None, 
        threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves images by text query, accepting override parameters.
        """
        if not query:
            return []
        
        # Use provided values or fall back to defaults
        k = top_k or self.top_k
        sim_threshold = threshold or self.cross_modal_threshold
        
        try:
            query_embedding = multimodal_embedder.embed_text([query])
            
            if not query_embedding:
                logger.warning("Failed to generate embedding for the text query.")
                return []
            
            results = vector_db.query(
                query_embeddings=query_embedding,
                n_results=k, # Use the resolved k value
                where={"content_type": "image_embedding"},
                collection_type="image"
            )
            
            # Pass the resolved threshold
            return self._process_results(results, "text", sim_threshold)

        except Exception as e:
            logger.error(f"Error during image retrieval by text: {e}")
            return []

    def retrieve_by_image(
        self, 
        image_path: str, 
        top_k: Optional[int] = None, 
        threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves images by image query, accepting override parameters.
        """
        if not image_path:
            return []
        
        # Use provided values or fall back to defaults
        k = top_k or self.top_k
        sim_threshold = threshold or self.similarity_threshold
        
        try:
            query_embedding = image_embedder.embed([image_path])
            
            if not query_embedding:
                logger.warning("Failed to generate embedding for the query image.")
                return []
            
            results = vector_db.query(
                query_embeddings=query_embedding,
                n_results=k, # Use the resolved k value
                where={"content_type": "image_embedding"},
                collection_type="image"
            )
            
            # Pass the resolved threshold
            return self._process_results(results, "image", sim_threshold)

        except Exception as e:
            logger.error(f"Error during image retrieval by image: {e}")
            return []

    def _process_results(self, results: Dict[str, Any], query_type: str, threshold: float) -> List[Dict[str, Any]]:
        """Process and format the results from a database query."""
        retrieved_docs = []
        if results['ids'] and results['ids'][0]:
            for i in range(len(results['ids'][0])):
                distance = results['distances'][0][i]
                similarity = 1 - distance
                
                if similarity < threshold:
                    continue
                    
                doc = {
                    "id": results['ids'][0][i],
                    "content": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "distance": distance,
                    "similarity": similarity,
                    "query_type": query_type
                }
                retrieved_docs.append(doc)
        
        logger.info(f"Retrieved {len(retrieved_docs)} relevant images for {query_type} query.")
        return retrieved_docs

# Create a singleton instance
image_retriever = ImageRetriever()

