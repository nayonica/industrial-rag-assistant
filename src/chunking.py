from langchain_text_splitters import RecursiveCharacterTextSplitter

input_file = "documents/equipment_manual.txt"

with open(input_file, "r", encoding="utf-8") as file:
    text = file.read()

# Split the document page by page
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

print("Total chunks:", len(documents))

for i, document in enumerate(documents[:5]):
    print(f"\n--- Chunk {i + 1} ---")
    print("Source:", document["source"])
    print("Page:", document["page"])
    print(document["text"])