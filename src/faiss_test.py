import faiss
import numpy as np

# Create 5 sample vectors
vectors = np.random.rand(5, 384).astype("float32")

# Create FAISS index
index = faiss.IndexFlatL2(384)

# Add vectors to FAISS
index.add(vectors)

print("FAISS is working!")
print("Number of vectors:", index.ntotal)