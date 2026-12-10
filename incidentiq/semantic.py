"""Sentence-Transformer embeddings persisted in ChromaDB."""
import chromadb
from sentence_transformers import SentenceTransformer

class SemanticIndex:
 def __init__(self,records,collection_name,persist_dir=".chroma"):
  self.model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
  self.client=chromadb.PersistentClient(path=persist_dir)
  self.collection=self.client.get_or_create_collection(collection_name,metadata={"hnsw:space":"cosine"})
  if records:
   texts=[r[0] for r in records]
   self.collection.upsert(ids=[f"{r[1]}-{r[2]}" for r in records],documents=texts,
    metadatas=[{"source":r[1],"chunk_id":r[2]} for r in records],
    embeddings=self.model.encode(texts,normalize_embeddings=True).tolist())
 def search(self,query,top_k=3):
  count=self.collection.count()
  if not count:return []
  result=self.collection.query(query_embeddings=self.model.encode([query],normalize_embeddings=True).tolist(),
                               n_results=min(top_k,count))
  return [{"text":d,"source":m["source"],"chunk_id":m["chunk_id"],
           "score":max(0.0,1-float(dist))}
          for d,m,dist in zip(result["documents"][0],result["metadatas"][0],result["distances"][0])]
