import faiss
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------
# 1. Load document
# --------------------------------

input_file = "documents/equipment_manual.txt"

with open(input_file, "r", encoding="utf-8") as file:
    text = file.read()


# --------------------------------
# 2. Split pages and create chunks
# --------------------------------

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


# --------------------------------
# 3. Load embedding model
# --------------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# --------------------------------
# 4. Load FAISS database
# --------------------------------

index = faiss.read_index(
    "vectorstore/index.faiss"
)


# --------------------------------
# 5. Ask question
# --------------------------------

question = input("Ask a question: ")


# --------------------------------
# 6. Create question embedding
# --------------------------------

question_embedding = model.encode(
    [question]
)

question_embedding = np.array(
    question_embedding
).astype("float32")


# --------------------------------
# 7. Semantic search
# --------------------------------

distances, indices = index.search(
    question_embedding,
    index.ntotal
)


# --------------------------------
# 8. Keyword matching
# --------------------------------

def clean_words(text):

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    # Remove common words
    stop_words = {
        "the",
        "is",
        "a",
        "an",
        "what",
        "should",
        "i",
        "do",
        "if",
        "are",
        "to",
        "and",
        "of",
        "in",
        "on",
        "for",
        "with",
        "my"
    }

    return set(
        word for word in words
        if word not in stop_words
    )


question_words = clean_words(question)


# --------------------------------
# 9. Combine semantic + keyword score
# --------------------------------

results = []

for position, index_number in enumerate(indices[0]):

    document = documents[index_number]

    document_words = clean_words(
        document["text"]
    )

    common_words = (
        question_words &
        document_words
    )

    keyword_score = len(common_words)

    semantic_distance = float(
        distances[0][position]
    )

    # Lower distance = better
    # Higher keyword score = better
    final_score = (
        keyword_score * 2
        - semantic_distance
    )

    results.append({
        "document": document,
        "distance": semantic_distance,
        "keyword_score": keyword_score,
        "final_score": final_score
    })


# --------------------------------
# 10. Sort by final score
# --------------------------------

results.sort(
    key=lambda x: x["final_score"],
    reverse=True
)


# --------------------------------
# 11. Display top 3 results
# --------------------------------

print("\nRelevant documents:\n")

for i, result in enumerate(results[:3]):

    document = result["document"]

    print(f"--- Result {i + 1} ---")

    print(
        "Source:",
        document["source"]
    )

    print(
        "Page:",
        document["page"]
    )

    print(
        "Semantic Distance:",
        result["distance"]
    )

    print(
        "Keyword Score:",
        result["keyword_score"]
    )

    print(
        "Final Score:",
        result["final_score"]
    )

    print(
        document["text"]
    )

    print()