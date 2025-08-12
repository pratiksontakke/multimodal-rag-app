from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import List
from ..models.schemas import RetrievedChunk
from ..config.settings import settings


llm = ChatGoogleGenerativeAI(
    model=settings.GENERATION_MODEL_NAME,
    google_api_key=settings.GEMINI_API_KEY,
    temperature=0.5, # Keep the output factual
)

RAG_PROMPT_MESSAGES = [
    (
        "system",
        """You are a helpful assistant for a question-answering task. 
Use only the following context to answer the user's question. 
If you cannot answer the question based on the context, state that you cannot find the answer in the provided documents.
Be concise and professional.""",
    ),
    ("human", "CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}"),
]

prompt = ChatPromptTemplate.from_messages(RAG_PROMPT_MESSAGES)

rag_chain = prompt | llm | StrOutputParser()


def generate_answer(query: str, context_chunks: List[RetrievedChunk]) -> str:
    """
    Generates a final answer using the LLM based on the retrieved context.

    Args:
        query (str): The user's original query.
        context_chunks (List[RetrievedChunk]): The context retrieved from the vector store.

    Returns:
        str: The final, synthesized answer.
    """
    if not context_chunks:
        return "Could not find any relevant information in the documents."

    context_str = "\n\n---\n\n".join([chunk.content for chunk in context_chunks])
    
    print("Generating final answer with LLM...")
    answer = rag_chain.invoke({"context": context_str, "question": query})
    
    return answer