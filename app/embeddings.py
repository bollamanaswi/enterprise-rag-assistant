from sentence_transformers import SentenceTransformer

from app.document_loader import load_pdf
from app.chunking import chunk_text


model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


def generate_embeddings(texts):

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


if __name__ == "__main__":

    text = load_pdf("data/documents/employee_policy.pdf")

    chunks = chunk_text(text, chunk_size=150, overlap=30)

    embeddings = generate_embeddings(chunks)

    print("Total chunks:", len(chunks))

    print("Embedding shape:", embeddings.shape)

    print("First chunk:")
    print(chunks[0])

    print("First 10 embedding values:")
    print(embeddings[0][:10])