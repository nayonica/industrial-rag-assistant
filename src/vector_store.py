import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Read extracted text
input_file = "documents/equipment_manual.txt"

with open(input_file, "r", encoding="utf-8") as file:
    text = file.read()

# Split pages
pages = text.split("--- Page ")

documents = []

# Create chunks
for page in pages:
    if not page.strip():
        continue

    lines = page.split("\n", 1)

    page_number = lines[0].replace("---", "").strip()
    page_text = lines[1] if len(lines) > 1 else ""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_text(page_text)

    for chunk in chunks:
        documents.append({
            "text": chunk,
            "page": page_number,
            "source": "equipment_manual.pdf"
        })

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
texts = [document["text"] for document in documents]
embeddings = model.encode(texts)

# Convert embeddings to float32
embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

# Add embeddings
index.add(embeddings)

print("FAISS vector database created!")
print("Total chunks stored:", index.ntotal)
print("Vector dimension:", dimension)
import os

os.makedirs("vectorstore", exist_ok=True)

faiss.write_index(index, "vectorstore/index.faiss")

np.save("vectorstore/embeddings.npy", embeddings)

print("FAISS database saved successfully!")