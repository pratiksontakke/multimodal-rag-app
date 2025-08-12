# api/utils/file_loader.py
from langchain_community.document_loaders import PyPDFLoader, UnstructuredFileLoader, Docx2txtLoader
from langchain.docstore.document import Document
from typing import List
import os

# Define a mapping from file extension to loader class
LOADER_MAPPING = {
    ".pdf": (PyPDFLoader, {}),
    ".docx": (Docx2txtLoader, {}),
    # Add other file types and their loaders here
    # ".txt": (TextLoader, {"encoding": "utf8"}),
}

def load_document(file_path: str) -> List[Document]:
    """
    Loads a document from the given file path and returns its content.
    Uses a mapping to select the appropriate loader for the file type.

    Args:
        file_path (str): The path to the file to be loaded.

    Returns:
        List[Document]: A list of Document objects from LangChain.
                        Each Document represents a page or the whole file.
    
    Raises:
        ValueError: If the file extension is not supported.
"""
    # Get the file extension and check if it's in our mapping
    ext = "." + file_path.rsplit(".", 1)[-1]
    if ext in LOADER_MAPPING:
        loader_class, loader_args = LOADER_MAPPING[ext]
        
        # Initialize the loader with the file path and any arguments
        loader = loader_class(file_path, **loader_args)
        
        # Load the documents (some loaders return a list of docs, e.g., one per page)
        print(f"Loading document with {loader_class.__name__}")
        return loader.load()
    else:
        raise ValueError(f"Unsupported file extension: '{ext}'")