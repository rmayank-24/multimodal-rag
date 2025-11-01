import google.generativeai as genai
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import PIL.Image
from src.core.config import settings
# --- ##### NEW: Import ChatHistoryItem ##### ---
from src.models.schemas import ChatHistoryItem

logger = logging.getLogger(__name__)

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

    # --- ##### UPDATED: Method signature now accepts history ##### ---
    def generate_answer(
        self, 
        query: str, 
        context: List[Dict[str, Any]],
        history: Optional[List[ChatHistoryItem]] = None
    ) -> str:
        """
        Generates an answer to a query based on the provided context and history.
        
        Args:
            query: The user's query.
            context: A list of retrieved documents.
            history: A list of previous user/model messages.
            
        Returns:
            The generated answer as a string.
        """
        if not self.model:
            logger.warning("Gemini model is not initialized. Cannot generate answer.")
            return "The LLM is not configured to generate an answer."

        if not context and not history:
            return "I could not find any relevant information to answer your question."
        
        if not context:
            logger.warning("No context provided, but history exists. Answering based on history only.")
            context_text = "No new context found. Answer based on the conversation history."
        else:
            context_text = "\n\n".join([
                f"Source: {doc['metadata']['source']} (Page: {doc['metadata'].get('page_number', 'N/A')}, Similarity: {doc['similarity']:.4f})\n"
                f"Content: {doc['content']}"
                for doc in context
            ])

        # --- ##### NEW: Build formatted history string ##### ---
        history_text = ""
        if history:
            for item in history:
                # Make role title case (e.g., "user" -> "User")
                history_text += f"{item.role.title()}: {item.content}\n"
            history_text += "\n---\n\n"
        # --- ##### END OF NEW CODE ##### ---


        # --- ##### UPDATED: New prompt includes history ##### ---
        prompt = f"""
        You are an expert Q&A assistant. Your task is to answer the user's question based on the provided conversation history and the new context.

        IMPORTANT: The context is from a mix of sources, including digital text and text extracted from scanned documents via OCR. This OCR text may be fragmented, contain errors (e.g., "Markcting" instead of "Marketing"), or be split awkwardly across different chunks.

        Follow these instructions:
        1.  First, review the 'Conversation History' (if any) to understand the follow-up question.
        2.  Then, find the answer in the new 'Context' snippets.
        3.  **Synthesize and logically connect** fragmented information. For example, if one snippet contains a heading like "V. LITERATURE REVIEW" and the next snippet contains the text for that section, you must connect them to answer a question about the "literature review".
        4.  **Correct obvious OCR mistakes** (e.g., "Ma-kelirg" should be "Marketing").
        5.  For questions asking "what are" or "list", be comprehensive and extract ALL relevant items, even if they are spread across multiple context snippets.
        6.  Base your answer *only* on the provided history and context. Do not add external knowledge.
        7.  If the context is relevant but does not contain a direct answer to the question, state that you could not find the specific answer in the provided documents.
        8.  If the context is not relevant at all, simply state: "I could not find the answer in the provided documents."

        Conversation History:
        ---
        {history_text}
        ---

        Context:
        ---
        {context_text}
        ---

        Question: {query}

        Answer (be comprehensive, synthesize fragmented text, and correct OCR errors):
        """
        # --- ##### END OF NEW PROMPT ##### ---
        
        logger.debug(f"Sending follow prompt to Gemini:\n{prompt}")

        try:
            response = self.model.generate_content(prompt)
            # Add a check for empty or invalid response from Gemini
            if not response.text or response.text.strip() == "":
                logger.warning("Gemini returned an empty response.")
                return "The LLM generated an empty response."
            return response.text
        except Exception as e:
            logger.error(f"Error generating answer from Gemini: {e}")
            return "An error occurred while generating the answer."

    def analyze_image_with_vision(self, image_path: str, query: str, timeout: int = 30) -> Optional[str]:
        """
        Use Gemini Vision API to directly analyze an image and answer a query.
        This bypasses OCR and is more accurate for complex images.
        
        Args:
            image_path: Path to the image file
            query: The user's query about the image
            timeout: Timeout in seconds (default: 30)
            
        Returns:
            The generated answer as a string, or None if error/timeout
        """
        if not self.model:
            logger.warning("Gemini model is not initialized. Cannot analyze image.")
            return None
        
        try:
            # Load the image
            img = PIL.Image.open(image_path)
            
            # Create a prompt for vision analysis
            prompt = f"""
            Analyze this image carefully and answer the following question: {query}
            
            Important instructions:
            - If the question asks to list items (e.g., "what are", "list", "types of"), extract ALL items visible in the image
            - Be comprehensive and thorough
            - Read all text clearly visible in the image
            - For lists or categories, make sure to include every item you can see
            
            Question: {query}
            
            Answer:
            """
            
            # Use Gemini Vision to analyze the image with timeout
            # Note: Gemini API doesn't have built-in timeout, but we can configure generation_config
            try:
                response = self.model.generate_content(
                    [prompt, img],
                    generation_config=genai.types.GenerationConfig(
                        max_output_tokens=1024,  # Limit output to speed up
                        temperature=0.1  # Lower temperature for more focused responses
                    )
                )
                
                if not response.text or response.text.strip() == "":
                    logger.warning("Gemini Vision returned an empty response.")
                    return None
                
                logger.info(f"Successfully analyzed image {image_path} with Gemini Vision")
                return response.text.strip()
                
            except Exception as api_error:
                logger.error(f"Gemini Vision API error: {api_error}")
                return None
            
        except TimeoutError:
            logger.warning(f"Gemini Vision timeout after {timeout}s for image {image_path}")
            return None
        except Exception as e:
            logger.error(f"Error analyzing image with Gemini Vision: {e}", exc_info=True)
            return None

# Create a singleton instance
gemini_llm = GeminiLLM()

