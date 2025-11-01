import google.generativeai as genai
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import PIL.Image
from src.core.config import settings
import time # Import time for retries

logger = logging.getLogger(__name__)

# Helper function for retries
def generate_with_retry(model, prompt, max_retries=3, initial_delay=2):
    """Attempts to generate content with exponential backoff."""
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt)
            
            if not response.candidates:
                 logger.warning(f"Gemini returned no candidates. Finish Reason: {response.prompt_feedback.block_reason}")
                 return None
            
            candidate = response.candidates[0]
            if candidate.finish_reason.name != "STOP":
                 logger.warning(f"Gemini generation stopped for a non-STOP reason: {candidate.finish_reason.name}")
                 if candidate.finish_reason.name == "SAFETY":
                     return "Response blocked due to safety settings."
                 return None
            
            if not candidate.content.parts or not candidate.content.parts[0].text:
                 logger.warning("Gemini returned an empty response part.")
                 return None

            return candidate.content.parts[0].text
        
        except Exception as e:
            logger.error(f"Gemini API error (Attempt {attempt + 1}/{max_retries}): {e}")
            if "500 An internal error" in str(e) and attempt < max_retries - 1:
                logger.warning(f"Retrying in {delay} seconds...")
                time.sleep(delay)
                delay *= 2
            else:
                raise e
    
    logger.error("Failed to generate content after all retries.")
    return None


class GeminiLLM:
    """Handles interactions with the Google Gemini API."""

    def __init__(self):
        """Initialize the Gemini client."""
        if not settings.gemini_api_key:
            logger.error("GEMINI_API_KEY not found in settings. Gemini LLM will not be available.")
            self.model = None
            return
            
        try:
            genai.configure(api_key=settings.gemini_api_key)
            self.model = genai.GenerativeModel('gemini-flash-latest')
            logger.info("Gemini LLM initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini LLM: {e}")
            self.model = None

    def generate_answer(self, query: str, context: List[Dict[str, Any]], history: List[Dict[str, Any]]) -> str:
        """
        Generates an answer to a query based on the provided context and history.
        """
        if not self.model:
            logger.warning("Gemini model is not initialized. Cannot generate answer.")
            return "The LLM is not configured to generate an answer."

        if not context:
            return "I could not find any relevant information to answer your question."

        # Format context
        context_text = "\n\n".join([
            f"Source: {doc['metadata']['source']} (Page: {doc['metadata'].get('page_number', 'N/A')}, Rerank Score: {doc.get('rerank_score', 'N/A'):.4f})\n"
            f"Content: {doc['content']}"
            for doc in context
        ])
        
        # --- THIS IS THE FIX ---
        # Use dot notation (item.role, item.text) for Pydantic objects
        history_text = "\n".join([f"{item.role}: {item.text}" for item in history])
        # --- END OF FIX ---

        prompt = f"""
        You are an expert Q&A assistant. Your task is to answer the user's question based *only* on the provided context and conversation history.

        IMPORTANT: The context is from a mix of sources, including digital text and text extracted from scanned documents via OCR. This OCR text may be fragmented or contain errors (e.g., "Markcting" instead of "Marketing").

        Follow these instructions:
        1.  Carefully read the question, the history, and all provided context snippets.
        2.  **Synthesize and logically connect** fragmented information from the context.
        3.  **Correct obvious OCR mistakes** (e.g., "Ma-kelirg" should be "Marketing").
        4.  Base your answer *only* on the context and history. Do not add external knowledge.
        5.  If the context is relevant but does not contain a direct answer, state that.
        6.  If the context is not relevant at all, state: "I could not find the answer in the provided documents."

        ---
        CONVERSATION HISTORY:
        {history_text}
        ---
        CONTEXT:
        {context_text}
        ---

        Question: {query}

        Answer (be comprehensive, synthesize fragmented text, and correct OCR errors):
        """
        
        logger.debug(f"Sending follow prompt to Gemini...")

        try:
            response_text = generate_with_retry(self.model, prompt)
            
            if response_text is None:
                logger.warning("Gemini returned an empty or failed response.")
                return "The LLM generated an empty response or failed after retries."
            
            return response_text
        
        except Exception as e:
            logger.error(f"Error generating answer from Gemini: {e}")
            return "An error occurred while generating the answer."

    def analyze_image_with_vision(self, image_path: str, query: str) -> Optional[str]:
        """
        Use Gemini Vision API to directly analyze an image and answer a query.
        """
        if not self.model:
            logger.warning("Gemini model is not initialized. Cannot analyze image.")
            return None
        
        try:
            img = PIL.Image.open(image_path)
            
            prompt_parts = [
                f"""
                Analyze this image carefully and answer the following question: {query}
                
                Important instructions:
                - If the question asks to list items (e.g., "what are", "list", "types of"), extract ALL items visible in the image.
                - Be comprehensive and thorough. Read all text clearly visible in the image.
                - For lists or categories, make sure to include every item you can see.
                
                Question: {query}
                
                Answer:
                """,
                img
            ]
            
            logger.info(f"Analyzing image {image_path} with Gemini Vision...")
            
            response_text = generate_with_retry(self.model, prompt_parts)
            
            if response_text is None:
                logger.warning(f"Gemini Vision returned an empty or failed response for {image_path}.")
                return None
            
            logger.info(f"Successfully analyzed image {image_path} with Gemini Vision")
            return response_text.strip()

        except Exception as e:
            logger.error(f"Error analyzing image with Gemini Vision: {e}", exc_info=True)
            return None

# Create a singleton instance
gemini_llm = GeminiLLM()

