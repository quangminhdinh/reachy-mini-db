from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

def ensure_collection(client: QdrantClient, name: str, dim: int):
  existing = {c.name for c in client.get_collections().collections}
  if name not in existing:
    client.create_collection(
      collection_name=name,
      vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
