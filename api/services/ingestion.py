# api/services/ingestion.py
from ..utils.file_loader import load_document
from ..utils.text_splitter import chunk_documents
from ..vectorstore.store import add_documents_to_store 

def ingest_file(file_path: str) -> dict:
    """
    Processes a single uploaded file, chunks it, embeds it, and stores it.
    """
    try:
        # Step 1: Load
        print("Loading document...")
        documents = load_document(file_path)
        if not documents:
            return {"status": "error", "message": "Could not load any content from the document."}

        # Step 2: Chunk
        print("Chunking document...")
        chunked_docs = chunk_documents(documents)
        
        # Step 3: Embed and Store
        add_documents_to_store(chunked_docs)

        # --- V-V-V THIS IS THE FIX V-V-V ---
        # Return a simple, clean confirmation message.
        return {
            "status": "success",
            "filename": file_path.rsplit("/", 1)[-1],
            "message": f"Successfully ingested and embedded {len(chunked_docs)} chunks."
        }
        # --- A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A ---

    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": f"An unexpected error occurred: {e}"}