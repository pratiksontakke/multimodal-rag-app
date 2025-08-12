# api/services/ingestion.py
from ..utils.file_loader import load_document
from ..utils.text_splitter import chunk_documents # <-- Import the new function
from typing import List
from ..vectorstore.store import add_documents_to_store 

def ingest_file(file_path: str) -> dict:
    """
    Processes a single uploaded file.

    1. Loads the document using the appropriate file loader.
    2. Chunks the document into smaller, manageable pieces.
    3. (Future) Embeds the chunks.
    4. (Future) Stores the embeddings in the vector store.

    Args:
        file_path (str): The temporary path of the uploaded file.

    Returns:
        dict: A result dictionary containing metadata and the processed chunks.
"""
    try:
        documents = load_document(file_path)
        if not documents:
            return {"status": "error", "message": "Could not load any content from the document."}

        chunked_docs = chunk_documents(documents)
        
        chunked_texts = [doc.page_content for doc in chunked_docs]
        
        print("Adding chunks to vector store...")
        add_documents_to_store(chunked_docs)

        return {
            "status": "success",
            "filename": file_path.rsplit("/", 1)[-1],
            "document_count": len(documents),
            "chunk_count": len(chunked_docs),
            "chunks": chunked_texts
        }

    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": f"An unexpected error occurred: {e}"}