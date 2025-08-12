# api/vectorstore/embeddings.py
from langchain_openai import OpenAIEmbeddings
from ..config.settings import settings

# LangChain's OpenAIEmbeddings wrapper handles the API key and client setup automatically.
# It will look for the OPENAI_API_KEY in the environment variables, which our
# settings module loads from the .env file.
# We can create a single, importable instance for use across the application.

embedding_model = OpenAIEmbeddings(
    model=settings.EMBEDDING_MODEL_NAME,
    openai_api_key=settings.OPENAI_API_KEY
)