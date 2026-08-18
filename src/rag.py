import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -----------------------------
# 1. Load document
# -----------------------------

input_file = "documents/equipment_manual.txt"

with open(input_file, "r", encoding="utf-8") as file:
    text = file.read()

# -----------------------------
# 2. Create chunks with metadata
# -----------------------------

pages = text.split("--- Page ")

documents = []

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

# -----------------------------
# 3. Load embedding model
# -----------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# 4. Load FAISS database
# -----------------------------

index = faiss.read_index("vectorstore/index.faiss")

# -----------------------------
# 5. Ask question
# -----------------------------

question = input("Ask a question: ")

# -----------------------------
# 6. Convert question to embedding
# -----------------------------

question_embedding = model.encode([question])

question_embedding = np.array(
    question_embedding
).astype("float32")

# -----------------------------
# 7. Retrieve relevant chunks
# -----------------------------

k = 3

distances, indices = index.search(
    question_embedding,
    k
)

retrieved_documents = []

for index_number in indices[0]:
    retrieved_documents.append(
        documents[index_number]
    )

# -----------------------------
# 8. Build context
# -----------------------------

context = ""

for document in retrieved_documents:
    context += f"""
Source: {document['source']}
Page: {document['page']}

{document['text']}

-------------------------
"""

# -----------------------------
# 9. Create grounded prompt
# -----------------------------

prompt = f"""
You are an industrial documentation assistant.

Answer the user's question ONLY using the information
provided in the context below.

Rules:
1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer is not present in the context, say:
"The provided documents do not contain sufficient information to answer this question."
4. Give a concise answer.

Context:
{context}

User Question:
{question}

Answer:
"""

# -----------------------------
# 10. Send to Ollama
# -----------------------------

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    }
)

result = response.json()

# -----------------------------
# 11. Display answer
# -----------------------------

print("\nANSWER:")
print(result["response"])

# -----------------------------
# 12. Display best source
# -----------------------------

print("\nSOURCE:")

best_document = retrieved_documents[0]

print(
    f"- {best_document['source']}, "
    f"Page {best_document['page']}"
)