# src/api/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import documents, queries
from src.core.config import settings

# Create the FastAPI app instance
app = FastAPI(
    title=settings.app_name,
    description="A Retrieval-Augmented Generation system for querying text, images, and PDFs.",
    version="1.0.0",
)

# Configure CORS middleware to allow requests from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the routers for different endpoints
app.include_router(documents.router, prefix="/documents", tags=["documents"])
app.include_router(queries.router, prefix="/query", tags=["queries"])

@app.get("/", tags=["root"])
async def read_root():
    """Root endpoint to check if the API is running."""
    return {
        "message": f"Welcome to the {settings.app_name} API.",
        "docs": "/docs",
        "status": "running"
    }

@app.get("/health", tags=["health"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}