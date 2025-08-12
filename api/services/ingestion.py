from ..utils.file_loader import load_document
from ..utils.text_splitter import chunk_documents
from ..vectorstore.store import add_documents_to_store 

def ingest_file(file_path: str) -> dict:
    """
    Processes a single uploaded file, chunks it, embeds it, and stores it.
    """
    try:
        print("Loading document...")
        documents = load_document(file_path)
        if not documents:
            return {"status": "error", "message": "Could not load any content from the document."}

        print("Chunking document...")
        chunked_docs = chunk_documents(documents)
        
        add_documents_to_store(chunked_docs)

        return {
            "status": "success",
            "filename": file_path.rsplit("/", 1)[-1],
            "message": f"Successfully ingested and embedded {len(chunked_docs)} chunks."
        }

    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {"status": "error", "message": f"An unexpected error occurred: {e}"}