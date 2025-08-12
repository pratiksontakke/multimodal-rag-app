from langchain_openai import OpenAIEmbeddings
from ..config.settings import settings

embedding_model = OpenAIEmbeddings(
    model=settings.EMBEDDING_MODEL_NAME,
    openai_api_key=settings.OPENAI_API_KEY
)