from tempfile import TemporaryDirectory

from app.vector_store import VectorStore
from app.embeddings import generate_embeddings


def test_document_deletion():

    with TemporaryDirectory() as test_dir:

        store = VectorStore(
            storage_dir=test_dir
        )

        chunks = [
            {
                "text": "Employees receive 24 annual leaves.",
                "source": "employee_policy.pdf",
                "page": 1,
                "chunk_id": 1
            },
            {
                "text": "Passwords must be changed every 90 days.",
                "source": "security_policy.pdf",
                "page": 1,
                "chunk_id": 1
            },
            {
                "text": "Employees receive 12 sick leaves.",
                "source": "employee_policy.pdf",
                "page": 1,
                "chunk_id": 2
            }
        ]

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = generate_embeddings(texts)

        store.add_documents(
            chunks,
            embeddings
        )

        store.save()

        print("\nBefore deletion:")

        print("Documents:", store.get_documents())

        print("Total chunks:", store.get_total_chunks())

        removed = store.delete_document(
            "security_policy.pdf"
        )

        print("\nRemoved chunks:", removed)

        print("\nAfter deletion:")

        print("Documents:", store.get_documents())

        print("Total chunks:", store.get_total_chunks())

        assert removed == 1

        assert store.get_total_chunks() == 2

        assert "security_policy.pdf" not in store.get_documents()

        restored_store = VectorStore(
            storage_dir=test_dir
        )

        assert restored_store.load()

        assert restored_store.get_total_chunks() == 2

        assert restored_store.get_documents() == [
            "employee_policy.pdf"
        ]

        query = generate_embeddings(
            ["How many sick leaves are allowed?"]
        )[0]

        results = restored_store.search(
            query,
            top_k=2
        )

        assert len(results) == 2

        assert all(
            result["source"] == "employee_policy.pdf"
            for result in results
        )

        assert restored_store.delete_document(
            "nonexistent.pdf"
        ) == 0

        print("\nAll deletion tests passed.")


if __name__ == "__main__":

    test_document_deletion()