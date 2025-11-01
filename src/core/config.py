# src/core/config.py
import os
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # API Configuration
    app_name: str = "Multimodal RAG System"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    
    # Gemini API
    gemini_api_key: str
    # --- THIS IS THE FIX ---
    gemini_vision_timeout: int = 55 # Timeout in seconds for Vision API calls
    # --- END OF FIX ---
    
    # Database
    chroma_persist_directory: str = "./data/chroma"
    chroma_text_collection_name: str = "text_documents"
    chroma_image_collection_name: str = "image_documents"
    
    # Processing
    max_file_size_mb: int = 10
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Retrieval
    top_k: int = 5
    similarity_threshold: float = 0.3
    cross_modal_similarity_threshold: float = 0.25 
    
    # Embedding Models
    text_embedding_model: str = "all-MiniLM-L6-v2"
    image_embedding_model: str = "ViT-B-32-quickgelu"
    
    class Config:
        env_file = ".env"

# Create a single settings instance to be used throughout the application
settings = Settings()
