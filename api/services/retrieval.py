# api/services/retrieval.py
from ..vectorstore.embeddings import embedding_model
from ..vectorstore.store import collection
from ..models.schemas import RetrievedChunk

def retrieve_relevant_chunks(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    """
    Retrieves the most relevant document chunks for a given query.

    Args:
        query (str): The user's query.
        top_k (int): The number of top chunks to retrieve.

    Returns:
        list[RetrievedChunk]: A list of the top_k most relevant chunks.
    """
    # 1. Embed the user's query using the same embedding model
    print(f"Embedding query: '{query}'")
    query_embedding = embedding_model.embed_query(query)

    # 2. Query the ChromaDB collection
    #    Chroma returns a dictionary with lists for ids, documents, metadatas, and distances
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    # 3. Process and format the results
    retrieved_chunks = []
    if results:
        for i in range(len(results["ids"][0])):
            chunk = RetrievedChunk(
                content=results["documents"][0][i],
                metadata=results["metadatas"][0][i],
                score=results["distances"][0][i] # Chroma uses distance; lower is better
            )
            retrieved_chunks.append(chunk)
    
    print(f"Retrieved {len(retrieved_chunks)} chunks.")
    return retrieved_chunks