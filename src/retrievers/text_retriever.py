import logging
from typing import List, Dict, Any, Optional
import re

from src.core.database import vector_db
from src.core.config import settings
from src.utils.embeddings import text_embedder
# No need to import reranker here, we'll do that in the API route

logger = logging.getLogger(__name__)

class TextRetriever:
    """
    Retrieves relevant text documents using Hybrid Search (Dense + Sparse)
    and prepares them for reranking.
    """

    def __init__(self):
        """Initialize the text retriever."""
        self.default_top_k = settings.top_k
        self.default_similarity_threshold = settings.similarity_threshold

    def _get_sparse_filter(self, query: str) -> Dict[str, Any]:
        """
        Creates a ChromaDB 'where_document' filter for sparse, keyword-based search.
        """
        # Simple tokenization: lowercase, alphanumeric words only
        words = re.findall(r'\b\w+\b', query.lower())
        if not words:
            return {}
        
        # Create an $or filter to match any of the keywords
        # e.g., "social media" -> {"$or": [{"$contains": "social"}, {"$contains": "media"}]}
        sparse_filter = {
            "$or": [
                {"$contains": word} for word in words
            ]
        }
        return sparse_filter

    def _process_db_results(
        self, 
        results: Dict[str, Any], 
        threshold: float,
        is_dense_search: bool = True
    ) -> List[Dict[str, Any]]:
        """Helper function to process results from ChromaDB query."""
        processed_docs = []
        if not results['ids'] or not results['ids'][0]:
            return []

        for i in range(len(results['ids'][0])):
            doc_id = results['ids'][0][i]
            
            similarity = 0.0
            if is_dense_search and results['distances']:
                distance = results['distances'][0][i]
                similarity = 1 - distance  # Convert distance to similarity
                
                # Apply threshold *only* to dense search results
                if similarity < threshold:
                    continue
            
            doc = {
                "id": doc_id,
                "content": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                # 'similarity' will be the dense score, or 0.0 for sparse-only
                "similarity": similarity 
            }
            processed_docs.append(doc)
        return processed_docs

    def retrieve(
        self, 
        query: str, 
        top_k: Optional[int] = None, 
        threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        if not query:
            return []
        
        k = top_k or self.default_top_k
        sim_threshold = threshold or self.default_similarity_threshold
        
        # We will fetch k*2 candidates from each retriever to create a good pool
        # for the reranker.
        candidate_k = k * 2
        
        try:
            # --- 1. Dense (Semantic) Search ---
            query_embedding = text_embedder.embed([query])
            if not query_embedding:
                logger.warning("Failed to generate embedding for the query.")
                return []
            
            dense_results = vector_db.query(
                query_embeddings=query_embedding,
                n_results=candidate_k, 
                collection_type="text"
            )
            dense_docs = self._process_db_results(dense_results, sim_threshold, is_dense_search=True)
            logger.info(f"Dense search found {len(dense_docs)} candidates.")

            # --- 2. Sparse (Keyword) Search ---
            sparse_filter = self._get_sparse_filter(query)
            sparse_docs = []
            if sparse_filter:
                sparse_results = vector_db.query(
                    query_texts=[query], # Still need to pass this for some Chroma setups
                    where_document=sparse_filter,
                    n_results=candidate_k,
                    collection_type="text"
                )
                # We don't apply threshold to sparse, just get all matches
                sparse_docs = self._process_db_results(sparse_results, 0, is_dense_search=False)
                logger.info(f"Sparse search found {len(sparse_docs)} candidates.")

            # --- 3. Merge & Deduplicate Results ---
            # Use a dictionary to merge based on document ID
            merged_docs: Dict[str, Dict[str, Any]] = {}
            
            # Add sparse docs first
            for doc in sparse_docs:
                merged_docs[doc['id']] = doc
            
            # Add dense docs, overwriting/merging with sparse
            for doc in dense_docs:
                if doc['id'] in merged_docs:
                    # Found in both! Use the dense doc since it has the similarity score
                    merged_docs[doc['id']]['similarity'] = doc['similarity']
                else:
                    # Only found in dense
                    merged_docs[doc['id']] = doc

            final_candidates = list(merged_docs.values())
            
            # We no longer sort here. We let the reranker do the final sorting.
            logger.info(f"Hybrid search retrieved {len(final_candidates)} total unique candidates for reranking.")
            
            return final_candidates

        except Exception as e:
            logger.error(f"Error during hybrid text retrieval: {e}", exc_info=True)
            return []

# Create a singleton instance
text_retriever = TextRetriever()
