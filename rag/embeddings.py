from langchain_openai import OpenAIEmbeddings
from config import OPENAI_EMBEDDING_MODEL, OPENAI_EMBEDDING_DIMENSIONS


def get_embeddings() -> OpenAIEmbeddings:
    """Create the OpenAI embedding client. API key is read from OPENAI_API_KEY."""
    return OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL, dimensions=OPENAI_EMBEDDING_DIMENSIONS)
