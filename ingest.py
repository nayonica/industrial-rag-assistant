import pymupdf

pdf_path = "documents/equipment_manual.pdf"
output_path = "documents/equipment_manual.txt"

document = pymupdf.open(pdf_path)

with open(output_path, "w", encoding="utf-8") as file:
    for page_number, page in enumerate(document):
        text = page.get_text()

        file.write(f"\n--- Page {page_number + 1} ---\n")
        file.write(text)

document.close()

print("Text extraction completed!")
print("Saved to:", output_path)