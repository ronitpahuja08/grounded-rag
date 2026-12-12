"""Reproduce a tiny offline retrieval case using synthetic policy excerpts."""

from grounded_rag.embeddings import LocalHashEmbeddingProvider
from grounded_rag.models import Chunk, RetrievalQuery
from grounded_rag.retrieval import SemanticRetriever
from grounded_rag.vector_index import InMemoryVectorIndex

documents = (
    ("refund", "refunds.md", "Refund requests are accepted within 30 days."),
    ("delivery", "shipping.md", "Standard shipping takes five business days."),
)
provider = LocalHashEmbeddingProvider(dimensions=256)
index = InMemoryVectorIndex(dimensions=256)
for chunk_id, source, text in documents:
    chunk = Chunk(
        id=chunk_id, document_id=chunk_id, content=text, index=0,
        start_char=0, end_char=len(text), metadata={"source": source},
    )
    index.upsert(chunk, provider.embed_query(text))

for question in ("refund requests within 30 days", "How do I change my password?"):
    result = SemanticRetriever(index, provider).retrieve(
        RetrievalQuery(text=question, mode="semantic", limit=1)
    )
    print(f"Question: {question}")
    for hit in result.hits:
        print(
            f"  {hit.chunk.metadata['source']} | score={hit.score:.3f} | "
            f"{hit.chunk.content}"
        )
