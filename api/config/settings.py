from pydantic_settings import BaseSettings, SettingsConfigDict
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class Settings(BaseSettings):
    """
    Loads and validates application settings from a .env file.
    """
    GEMINI_API_KEY: str
    OPENAI_API_KEY: str
    EMBEDDING_MODEL_NAME: str = "text-embedding-3-large"
    GENERATION_MODEL_NAME: str = "gemini-1.5-pro"

    # This tells pydantic-settings where to find the .env file
    model_config = SettingsConfigDict(
        env_file=os.path.join(PROJECT_ROOT, ".env"),
        env_file_encoding='utf-8',
        extra='ignore' # Ignore extra fields in the .env file
    )

# Create a single, importable instance of the settings
settings = Settings()