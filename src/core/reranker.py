import logging
from typing import List, Dict, Any
from sentence_transformers.cross_encoder import CrossEncoder

logger = logging.getLogger(__name__)

class Reranker:
    """Uses a Cross-Encoder model to rerank retrieved documents."""

    def __init__(self):
        """Initialize the Cross-Encoder model."""
        try:
            # --- THIS IS THE FIX ---
            # The model name needs the 'cross-encoder/' prefix
            model_name = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
            # --- END OF FIX ---
            
            self.model = CrossEncoder(model_name)
            logger.info(f"Cross-Encoder reranker model '{model_name}' loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load cross-encoder model: {e}")
            logger.error("Please ensure 'sentence-transformers' is installed.")
            self.model = None

    def rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]], 
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Reranks a list of documents based on their relevance to the query.
        
        Args:
            query: The user's query.
            documents: The list of candidate documents from hybrid search.
            top_k: The final number of documents to return.
            
        Returns:
            A sorted list of the top_k most relevant documents.
        """
        if not self.model:
            logger.warning("Reranker model is not available. Returning original documents.")
            # Fallback: sort by original similarity (best first)
            documents.sort(key=lambda x: x.get('similarity', 0.0), reverse=True)
            return documents[:top_k]
        
        if not documents:
            return []

        # Create pairs of [query, document_content] for the model
        pairs = [[query, doc['content']] for doc in documents]
        
        try:
            # Get scores from the model
            scores = self.model.predict(pairs)
            
            # Add the new score to each document
            for doc, score in zip(documents, scores):
                doc['rerank_score'] = float(score)
            
            # Sort documents by the new rerank_score (highest first)
            documents.sort(key=lambda x: x['rerank_score'], reverse=True)
            
            # Return the new top_k
            return documents[:top_k]

        except Exception as e:
            logger.error(f"Error during reranking: {e}")
            # Fallback in case of error
            documents.sort(key=lambda x: x.get('similarity', 0.0), reverse=True)
            return documents[:top_k]

# Create a singleton instance
reranker = Reranker()

