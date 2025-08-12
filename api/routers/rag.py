# api/routers/rag.py
from fastapi import APIRouter, UploadFile, File, HTTPException, Body
from ..services.ingestion import ingest_file
from ..services.retrieval import retrieve_relevant_chunks 
from ..models.schemas import QueryRequest, QueryResponse
from ..services.generation import generate_answer 

import shutil
import os

router = APIRouter()
TEMP_DIR = "temp_uploads"

@router.post("/ingest", tags=["1. Ingestion"])
async def ingest_data(file: UploadFile = File(...)):
    """
    Endpoint to upload and process a document.

    - Accepts a file upload (PDF, DOCX).
    - Saves the file to a temporary location.
    - Processes the file to extract text.
    - Deletes the temporary file.
    """
    if not os.path.exists(TEMP_DIR):
        os.makedirs(TEMP_DIR)
        
    temp_file_path = os.path.join(TEMP_DIR, file.filename)

    try:
        # Save the uploaded file to the temporary directory
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Pass the file path to the ingestion service
        result = ingest_file(temp_file_path)

        if result["status"] == "error":
            raise HTTPException(status_code=400, detail=result["message"])

        return result

    except HTTPException as e:
        # Re-raise HTTP exceptions to let FastAPI handle them
        raise e
    except Exception as e:
        # Catch any other unexpected errors
        raise HTTPException(status_code=500, detail=f"An internal server error occurred: {str(e)}")
    finally:
        # Ensure the temporary file is always cleaned up
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        # Close the file handle
        file.file.close()

@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["2. Retrieval & Generation"]
)
async def query_and_generate(request: QueryRequest = Body(...)):
    """
    Endpoint to perform a full RAG pipeline:
    1. Retrieve relevant document chunks from the vector store.
    2. Use an LLM to generate a synthesized answer based on the context.
    """
    try:
        # Step 1: Retrieve relevant chunks
        retrieved_chunks = retrieve_relevant_chunks(query=request.query)
        if not retrieved_chunks:
            raise HTTPException(
                status_code=404, 
                detail="No relevant documents found for the query."
            )

        # Step 2: Generate a final answer using the retrieved context
        final_answer = generate_answer(request.query, retrieved_chunks)

        # Step 3: Return the final answer and the source documents
        return QueryResponse(answer=final_answer, sources=retrieved_chunks)

    except Exception as e:
        print(f"Error during query and generation: {e}")
        raise HTTPException(status_code=500, detail=f"An internal server error occurred: {str(e)}")
