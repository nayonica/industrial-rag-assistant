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

# Load free local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract only text from chunks
texts = [document["text"] for document in documents]

# Create embeddings
embeddings = model.encode(texts)

print("Total chunks:", len(documents))
print("Embeddings created:", len(embeddings))
print("Vector size:", len(embeddings[0]))