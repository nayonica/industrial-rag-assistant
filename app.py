import streamlit as st
import faiss
import numpy as np
import re
import requests
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Industrial Knowledge Assistant",
    page_icon="🏭",
    layout="centered"
)


# ============================================================
# 2. TITLE
# ============================================================

st.title("🏭 Industrial Knowledge Assistant")

st.write(
    "Ask questions about the information available "
    "in the industrial documents."
)


# ============================================================
# 3. LOAD DOCUMENT
# ============================================================

input_file = "documents/equipment_manual.txt"

with open(input_file, "r", encoding="utf-8") as file:
    text = file.read()


# ============================================================
# 4. CREATE DOCUMENT CHUNKS
# ============================================================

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


# ============================================================
# 5. LOAD EMBEDDING MODEL
# ============================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


model = load_embedding_model()


# ============================================================
# 6. LOAD FAISS DATABASE
# ============================================================

@st.cache_resource
def load_faiss():

    return faiss.read_index(
        "vectorstore/index.faiss"
    )


index = load_faiss()


# ============================================================
# 7. KEYWORD CLEANING FUNCTION
# ============================================================

def clean_words(text):

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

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
        "my",
        "this",
        "that",
        "machine"
    }

    return set(
        word
        for word in words
        if word not in stop_words
    )


# ============================================================
# 8. QUESTION INPUT
# ============================================================

question = st.text_input(
    "Ask your question:",
    placeholder=(
        "Example: What should I check if the machine is overheating?"
    )
)


# ============================================================
# 9. ASK BUTTON
# ============================================================

if st.button("🔍 Ask"):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        # ====================================================
        # 10. CREATE QUESTION EMBEDDING
        # ====================================================

        question_embedding = model.encode(
            [question]
        )

        question_embedding = np.array(
            question_embedding
        ).astype("float32")


        # ====================================================
        # 11. SEMANTIC SEARCH
        # ====================================================

        distances, indices = index.search(
            question_embedding,
            index.ntotal
        )


        # ====================================================
        # 12. KEYWORD SEARCH
        # ====================================================

        question_words = clean_words(
            question
        )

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

            keyword_score = len(
                common_words
            )

            semantic_distance = float(
                distances[0][position]
            )

            # Combine semantic and keyword scores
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


        # ====================================================
        # 13. SORT RESULTS
        # ====================================================

        results.sort(
            key=lambda x: x["final_score"],
            reverse=True
        )


        # ====================================================
        # 14. SELECT TOP RESULTS
        # ====================================================

        top_results = results[:3]


        # ====================================================
        # 15. BUILD CONTEXT
        # ====================================================

        context = ""

        for result in top_results:

            document = result["document"]

            context += f"""
SOURCE: {document['source']}
PAGE: {document['page']}

{document['text']}

-------------------------
"""


        # ====================================================
        # 16. PROMPT FOR LLAMA
        # ====================================================

        prompt = f"""
You are an Industrial Knowledge Assistant.

Answer the user's question ONLY using the document
context provided below.

IMPORTANT RULES:

1. Do not use outside knowledge.

2. Do not invent information.

3. If the answer is not available in the document
context, respond exactly:

"The provided documents do not contain sufficient information to answer this question."

4. If the document contains a troubleshooting table,
pay attention to these columns:

Symptom
Probable Cause
Corrective Action

5. If the user asks what they should CHECK or DO,
prefer the information from the Corrective Action column.

6. Do not confuse Probable Cause with Corrective Action.

7. Give a short, clear answer.

8. Do not mention information that is not present
in the document.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""


        # ====================================================
        # 17. CALL OLLAMA
        # ====================================================

        try:

            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "llama3.2",
                    "prompt": prompt,
                    "stream": False
                },
                timeout=120
            )

            response.raise_for_status()

            result = response.json()

            answer = result.get(
                "response",
                ""
            )


            # =================================================
            # 18. DISPLAY ANSWER
            # =================================================

            st.subheader("💡 Answer")

            st.write(
                answer
            )


            # =================================================
            # 19. DISPLAY SOURCE
            # =================================================

            st.subheader("📄 Source")

            best_document = top_results[0]["document"]

            st.write(
                f"**{best_document['source']} — "
                f"Page {best_document['page']}**"
            )


        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to Ollama. "
                "Please make sure Ollama is running."
            )


        except requests.exceptions.Timeout:

            st.error(
                "Ollama took too long to respond. "
                "Please try again."
            )


        except Exception as e:

            st.error(
                f"An error occurred: {e}"
            )