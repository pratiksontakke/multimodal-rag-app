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
    print(f"Embedding query: '{query}'")
    query_embedding = embedding_model.embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    retrieved_chunks = []
    if results:
        for i in range(len(results["ids"][0])):
            chunk = RetrievedChunk(
                content=results["documents"][0][i],
                metadata=results["metadatas"][0][i],
                score=results["distances"][0][i]
            )
            retrieved_chunks.append(chunk)
    
    print(f"Retrieved {len(retrieved_chunks)} chunks.")
    return retrieved_chunks