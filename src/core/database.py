# src/core/database.py
import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Any, Optional
from src.core.config import settings
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorDatabase:
    """A wrapper class for ChromaDB operations with multiple collections."""

    def __init__(self):
        """Initialize the ChromaDB client and collections."""
        try:
            self.client = chromadb.PersistentClient(
                path=settings.chroma_persist_directory,
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True)
            )
            
            # Get or create separate collections for text and images
            self.text_collection = self.client.get_or_create_collection(
                name=settings.chroma_text_collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            self.image_collection = self.client.get_or_create_collection(
                name=settings.chroma_image_collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            
            logger.info("Connected to ChromaDB. Text and Image collections are ready.")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise

    def _get_collection(self, collection_type: str):
        """Helper method to get the correct collection by type."""
        if collection_type == "text":
            return self.text_collection
        elif collection_type == "image":
            return self.image_collection
        else:
            raise ValueError(f"Invalid collection type: {collection_type}")

    def add_documents(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        collection_type: str
    ) -> bool:
        try:
            collection = self._get_collection(collection_type)
            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            logger.info(f"Successfully added {len(ids)} documents to {collection_type} collection.")
            return True
        except Exception as e:
            logger.error(f"Error adding documents to ChromaDB: {e}")
            return False

    def query(
        self,
        query_embeddings: Optional[List[List[float]]] = None,
        query_texts: Optional[List[str]] = None,
        n_results: int = 10,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
        collection_type: str = "text"
    ) -> Dict[str, Any]:
        try:
            collection = self._get_collection(collection_type)
            results = collection.query(
                query_embeddings=query_embeddings,
                query_texts=query_texts,
                n_results=n_results,
                where=where,
                where_document=where_document
            )
            logger.info(f"Query successful on {collection_type} collection. Returned {len(results['ids'][0])} results.")
            return results
        except Exception as e:
            logger.error(f"Error querying ChromaDB: {e}")
            return {"ids": [[]], "distances": [[]], "metadatas": [[]], "documents": [[]]}

    def get_by_metadata(
        self,
        where: Optional[Dict[str, Any]] = None,
        collection_type: str = "text"
    ) -> Dict[str, Any]:
        """Get documents by metadata filter without requiring embeddings."""
        try:
            collection = self._get_collection(collection_type)
            
            # ChromaDB's get() method expects where clause directly
            # For multiple conditions, ChromaDB handles them as AND automatically
            # But if we have multiple keys, we might need to structure it properly
            results = collection.get(
                where=where
            )
            
            # Convert to same format as query results for consistency
            ids_list = results.get("ids", [])
            formatted_results = {
                "ids": [ids_list] if ids_list else [[]],
                "documents": [results.get("documents", [])] if ids_list else [[]],
                "metadatas": [results.get("metadatas", [])] if ids_list else [[]],
                "distances": [[]]  # No distances when using get()
            }
            logger.info(f"Get by metadata successful on {collection_type} collection. Returned {len(ids_list)} results with where={where}.")
            return formatted_results
        except Exception as e:
            logger.error(f"Error getting documents by metadata from ChromaDB: {e}", exc_info=True)
            return {"ids": [[]], "distances": [[]], "metadatas": [[]], "documents": [[]]}

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about all collections."""
        try:
            text_count = self.text_collection.count()
            image_count = self.image_collection.count()
            return {
                "text_collection": {
                    "name": settings.chroma_text_collection_name,
                    "document_count": text_count
                },
                "image_collection": {
                    "name": settings.chroma_image_collection_name,
                    "document_count": image_count
                },
                "persist_directory": settings.chroma_persist_directory
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {}

# Create a singleton instance
vector_db = VectorDatabase()