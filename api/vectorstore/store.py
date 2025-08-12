
import chromadb
from langchain_core.documents import Document
from typing import List
import uuid

from .embeddings import embedding_model 

client = chromadb.PersistentClient(path="./chroma")
collection_name = "multimodal_rag_collection"
collection = client.get_or_create_collection(name=collection_name)

def add_documents_to_store(documents: List[Document]):
    """
    Generates embeddings for a list of documents and adds them to the vector store.
    
    Args:
        documents (List[Document]): A list of LangChain Document objects (our chunks).
    """
    if not documents:
        return

    texts = [doc.page_content for doc in documents]
    metadatas = [doc.metadata for doc in documents]
    ids = [str(uuid.uuid4()) for _ in documents]
    
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = embedding_model.embed_documents(texts)
    print("Embeddings generated successfully.")
    
    collection.add(
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
        ids=ids
    )   
    print(f"Successfully added {len(documents)} chunks to the '{collection_name}' collection.")