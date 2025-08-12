from fastapi import FastAPI, APIRouter
from .config.settings import settings
from fastapi.responses import RedirectResponse
from .routers import rag 

app = FastAPI(
    title="Multimodal RAG API",
    description="An API for interacting with a multimodal RAG system.",
    version="1.0.0",
)

app.include_router(rag.router, prefix="/api/v1") # Add our new router with a prefix

@app.get("/health", tags=["Status"])
async def health_check():
    """A simple endpoint to check if the API is running."""
    return {"status": "ok", "message": "API is healthy"}

@app.get("/settings-check", tags=["Status"])
async def settings_check():
    """Endpoint to verify that API keys are loaded (shows only the first few chars)."""
    return {
        "gemini_key_loaded": f"{settings.GEMINI_API_KEY[:4]}...",
        "openai_key_loaded": f"{settings.OPENAI_API_KEY[:4]}...",
    }

@app.get("/", include_in_schema=False)  # hide from OpenAPI docs
async def root_redirect():
    """Redirect root path to /docs."""
    return RedirectResponse(url="/docs")