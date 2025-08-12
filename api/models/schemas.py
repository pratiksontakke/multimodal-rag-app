from pydantic import BaseModel, Field
from typing import List, Dict, Any

class QueryRequest(BaseModel):
    """
    Defines the shape of a request to the /query endpoint.
    """
    query: str = Field(
        ...,
        description="The natural language query to search for.",
        example="What is the difference between early and late fusion?"
    )

class RetrievedChunk(BaseModel):
    """
    Defines the shape of a single retrieved document chunk.
    """
    content: str
    metadata: Dict[str, Any]
    score: float

class QueryResponse(BaseModel):
    """
    Defines the shape of a successful response from the /query endpoint.
    Now includes the final generated answer and the source chunks.
    """
    answer: str = Field(..., description="The final, synthesized answer from the LLM.")
    sources: List[RetrievedChunk] = Field(..., description="The list of source chunks used to generate the answer.")
