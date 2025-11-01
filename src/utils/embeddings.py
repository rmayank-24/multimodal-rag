# src/utils/embeddings.py
import logging
from typing import List, Union
import torch
from sentence_transformers import SentenceTransformer
import open_clip
from PIL import Image
import io

from src.core.config import settings

logger = logging.getLogger(__name__)

class TextEmbedder:
    """Handles text embeddings using Sentence Transformers."""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.text_embedding_model
        logger.info(f"Loading text embedding model: {self.model_name}")
        try:
            self.model = SentenceTransformer(self.model_name)
            logger.info("Text embedding model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load text embedding model: {e}")
            raise

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            embeddings = self.model.encode(texts, convert_to_tensor=False)
            logger.info(f"Generated embeddings for {len(texts)} texts.")
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return []

class ImageEmbedder:
    """Handles image embeddings using OpenCLIP."""
    
    def __init__(self, model_name: str = None, pretrained: str = None):
        self.model_name = model_name or settings.image_embedding_model
        self.pretrained = pretrained or 'openai' # Use 'openai' as a reliable default
        
        logger.info(f"Loading image embedding model: {self.model_name}")
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name, 
                pretrained=self.pretrained
            )
            logger.info("Image embedding model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load image embedding model: {e}")
            logger.warning("Attempting to load a fallback model...")
            try:
                self.model, _, self.preprocess = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='openai')
                self.model_name = 'ViT-B-32-quickgelu'
                logger.info("Fallback image embedding model loaded successfully.")
            except Exception as fallback_e:
                logger.error(f"Failed to load fallback model: {fallback_e}")
                raise

    def embed(self, images: List[Union[str, bytes, Image.Image]]) -> List[List[float]]:
        if not images:
            return []
        
        processed_images = []
        for img in images:
            try:
                if isinstance(img, str):
                    image = Image.open(img).convert("RGB")
                elif isinstance(img, bytes):
                    image = Image.open(io.BytesIO(img)).convert("RGB")
                elif isinstance(img, Image.Image):
                    image = img.convert("RGB")
                else:
                    logger.warning(f"Unsupported image type: {type(img)}")
                    continue
                
                processed_images.append(self.preprocess(image))
            except Exception as e:
                logger.error(f"Error processing image: {e}")
                continue
        
        if not processed_images:
            return []
            
        try:
            image_tensor = torch.stack(processed_images)
            with torch.no_grad():
                embeddings = self.model.encode_image(image_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)  # Normalize
            logger.info(f"Generated embeddings for {len(processed_images)} images.")
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Error generating image embeddings: {e}")
            return []

# --- ADD THIS NEW CLASS ---
class MultimodalEmbedder:
    """Handles both text and image embeddings using OpenCLIP for cross-modal tasks."""

    def __init__(self, model_name: str = None, pretrained: str = None):
        """
        Initialize the multimodal embedder.
        """
        self.model_name = model_name or settings.image_embedding_model
        self.pretrained = pretrained or 'openai' # Use a common pretrained model
        
        logger.info(f"Loading multimodal embedding model: {self.model_name} with pretrained: {self.pretrained}")
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name, 
                pretrained=self.pretrained
            )
            # Get the tokenizer for text
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            logger.info("Multimodal embedding model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load multimodal embedding model: {e}")
            raise

    def embed_text(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for text, compatible with image embeddings."""
        if not texts:
            return []
        try:
            text_tokens = self.tokenizer(texts)
            with torch.no_grad():
                embeddings = self.model.encode_text(text_tokens)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)  # Normalize
            logger.info(f"Generated multimodal embeddings for {len(texts)} texts.")
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Error generating multimodal text embeddings: {e}")
            return []

    def embed_image(self, images: List[Union[str, bytes, Image.Image]]) -> List[List[float]]:
        """Generate embeddings for images, compatible with text embeddings."""
        if not images:
            return []
        
        processed_images = []
        for img in images:
            try:
                if isinstance(img, str):
                    image = Image.open(img).convert("RGB")
                elif isinstance(img, bytes):
                    image = Image.open(io.BytesIO(img)).convert("RGB")
                elif isinstance(img, Image.Image):
                    image = img.convert("RGB")
                else:
                    logger.warning(f"Unsupported image type: {type(img)}")
                    continue
                
                processed_images.append(self.preprocess(image))
            except Exception as e:
                logger.error(f"Error processing image: {e}")
                continue
        
        if not processed_images:
            return []
            
        try:
            image_tensor = torch.stack(processed_images)
            with torch.no_grad():
                embeddings = self.model.encode_image(image_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)  # Normalize
            logger.info(f"Generated multimodal embeddings for {len(processed_images)} images.")
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Error generating multimodal image embeddings: {e}")
            return []

# Create singleton instances for easy access
text_embedder = TextEmbedder()
image_embedder = ImageEmbedder()
multimodal_embedder = MultimodalEmbedder()