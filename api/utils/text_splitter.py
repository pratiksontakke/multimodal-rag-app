# api/utils/text_splitter.py
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from typing import List

def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Splits a list of documents into smaller chunks.

    This function uses a RecursiveCharacterTextSplitter to maintain semantic
    cohesion as much as possible.

    Args:
        documents (List[Document]): The list of documents to be chunked.

    Returns:
        List[Document]: A list of smaller document chunks, with metadata preserved.
"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,       # The maximum size of a chunk (in characters)
        chunk_overlap=100,    # The number of characters to overlap between chunks
        length_function=len,  # How the length of a chunk is measured
        is_separator_regex=False,
        separators=["\n\n", "\n", " ", ""], # Priority of separators
    )
    
    # The splitter can take a list of documents directly and will preserve
    # the metadata from the original documents in the resulting chunks.
    chunked_documents = text_splitter.split_documents(documents)
    
    print(f"Split {len(documents)} document(s) into {len(chunked_documents)} chunks.")
    
    return chunked_documents