from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_path):
    file_path = Path(file_path)

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            documents.append({
                "text": text.strip(),
                "source": file_path.name,
                "page": page_number
            })

    return documents


if __name__ == "__main__":

    documents = load_pdf(
        "data/documents/employee_policy.pdf"
    )

    for document in documents:

        print(document)