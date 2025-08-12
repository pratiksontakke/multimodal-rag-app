# api/services/generation.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import List
from ..models.schemas import RetrievedChunk
from ..config.settings import settings

# --- 1. Initialize the LLM ---
# We use Gemini Pro, integrated via LangChain's wrapper
llm = ChatGoogleGenerativeAI(
    model=settings.GENERATION_MODEL_NAME,
    google_api_key=settings.GEMINI_API_KEY,
    temperature=0.5, # Keep the output factual
)

# --- 2. Define the RAG Prompt Template ---
# This is the instruction set we give to the LLM.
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

# --- V-V-V-V-V --- (THIS IS THE FIX) --- V-V-V-V-V ---
# Use .from_messages() when your template is a list of messages
prompt = ChatPromptTemplate.from_messages(RAG_PROMPT_MESSAGES)

# --- 3. Create the Generation Chain ---
# This "chain" will automatically:
#   - Take the user's question and the retrieved context
#   - Format them into the prompt
#   - Send the formatted prompt to the LLM
#   - Parse the LLM's output into a simple string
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

    # Format the context by joining the content of all chunks
    context_str = "\n\n---\n\n".join([chunk.content for chunk in context_chunks])
    
    # Invoke the RAG chain to get the answer
    print("Generating final answer with LLM...")
    answer = rag_chain.invoke({"context": context_str, "question": query})
    
    return answer