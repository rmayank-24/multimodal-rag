import pytest
import pytest_asyncio
import httpx
import io
import os
import shutil

# --- FIX ---
# Import ASGITransport
from httpx import ASGITransport
# --- END FIX ---

from src.api.main import app  # Import our FastAPI app
from src.core.config import settings

# Ensure the test runs with the correct environment settings
# This assumes your .env file is in the root directory
settings.chroma_persist_directory = "./data/chroma_test"


@pytest_asyncio.fixture(scope="module")
async def async_client():
    """
    Create an async test client that runs against our FastAPI app.
    """
    # Clean up any old test database before starting
    if os.path.exists(settings.chroma_persist_directory):
        shutil.rmtree(settings.chroma_persist_directory)
        
    # --- FIX ---
    # Use ASGITransport to pass the app to the client
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
    # --- END FIX ---
        yield client
    
    # Clean up the test database after tests are done
    if os.path.exists(settings.chroma_persist_directory):
        shutil.rmtree(settings.chroma_persist_directory)

@pytest.mark.asyncio
async def test_health_check(async_client: httpx.AsyncClient):
    """Tests if the /health endpoint is working."""
    response = await async_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

@pytest.mark.asyncio
async def test_upload_and_query(async_client: httpx.AsyncClient):
    """
    Tests the full upload and query pipeline with a dummy text file.
    Note: This test requires the .env file to be present for GEMINI_API_KEY.
    """
    # 1. Create a dummy text file in memory
    dummy_content = "This is a test file about a blue bicycle. The blue bicycle is brand new."
    dummy_file = io.BytesIO(dummy_content.encode('utf-8'))
    
    # 2. Upload the file
    files = {'file': ('test_bicycle.txt', dummy_file, 'text/plain')}
    upload_response = await async_client.post("/documents/upload", files=files)
    
    assert upload_response.status_code == 200
    assert upload_response.json()["source"] == "test_bicycle.txt"

    # 3. Query the content of the file
    query_data = {
        "query": "What color is the bicycle?",
        "top_k": 1,
        "threshold": 0.1,
        "history": []
    }
    
    # --- ADDED DELAY ---
    # Give ChromaDB a moment to process the ingestion
    import asyncio
    await asyncio.sleep(2)
    # --- END DELAY ---

    query_response = await async_client.post("/query/", json=query_data)
    
    assert query_response.status_code == 200
    
    result = query_response.json()
    
    # 4. Check the answer
    assert "blue" in result["answer"].lower()
    assert "could not find" not in result["answer"].lower()
    
    # 5. Check the sources
    assert len(result["sources"]) > 0
    assert result["sources"][0]["metadata"]["source"] == "test_bicycle.txt"

