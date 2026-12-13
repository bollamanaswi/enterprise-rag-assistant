from pathlib import Path

from app.document_loader import load_pdf
from app.chunking import chunk_documents
from app.embeddings import generate_embeddings
from app.vector_store import VectorStore


CHUNK_SIZE = 500

CHUNK_OVERLAP = 100

DEFAULT_TOP_K = 3

DEFAULT_THRESHOLD = 0.35


class Retriever:

    def __init__(self, file_path=None, storage_dir=None):

        if storage_dir is None:

            self.vector_store = VectorStore()

        else:

            self.vector_store = VectorStore(
                storage_dir=storage_dir
            )

        self.documents = []

        if self.vector_store.load():

            self.documents = self.vector_store.get_documents()

            print("Existing knowledge base restored.")

        else:

            print("Creating a new knowledge base.")

        if file_path is not None:

            self.add_document(file_path)


    def add_document(self, file_path):

        file_path = Path(file_path)

        if not file_path.is_file():

            raise FileNotFoundError(
                f"Document not found: {file_path}"
            )

        if file_path.name in self.documents:

            return {
                "status": "duplicate",
                "source": file_path.name,
                "chunks_added": 0,
                "total_chunks": self.get_total_chunks()
            }

        documents = load_pdf(file_path)

        chunks = chunk_documents(
            documents,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        if not chunks:

            raise ValueError(
                "No readable text found in the document."
            )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = generate_embeddings(texts)

        self.vector_store.add_documents(
            chunks,
            embeddings
        )

        self.vector_store.save()

        self.documents = self.vector_store.get_documents()

        return {
            "status": "success",
            "source": file_path.name,
            "chunks_added": len(chunks),
            "total_chunks": self.get_total_chunks()
        }


    def delete_document(self, source):

        if source not in self.documents:

            return {
                "status": "not_found",
                "source": source,
                "chunks_removed": 0,
                "total_chunks": self.get_total_chunks()
            }

        removed_count = self.vector_store.delete_document(
            source
        )

        self.documents = self.vector_store.get_documents()

        return {
            "status": "success",
            "source": source,
            "chunks_removed": removed_count,
            "total_chunks": self.get_total_chunks()
        }


    def retrieve(
        self,
        question,
        top_k=DEFAULT_TOP_K,
        threshold=DEFAULT_THRESHOLD
    ):

        question = question.strip()

        if not question:

            return []

        if top_k < 1:

            raise ValueError(
                "Top-K must be greater than zero."
            )

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        total_chunks = self.get_total_chunks()

        if total_chunks == 0:

            return []

        top_k = min(top_k, total_chunks)

        query_embedding = generate_embeddings(
            [question]
        )[0]

        results = self.vector_store.search(
            query_embedding,
            top_k
        )

        filtered_results = [
            result
            for result in results
            if result["score"] >= threshold
        ]

        filtered_results.sort(
            key=lambda result: result["score"],
            reverse=True
        )

        return filtered_results


    def get_documents(self):

        return self.documents.copy()


    def get_total_chunks(self):

        return self.vector_store.get_total_chunks()


if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as test_dir:

        retriever = Retriever(
            storage_dir=test_dir
        )

        result = retriever.add_document(
            "data/documents/employee_policy.pdf"
        )

        print("\nDocument ingestion result:")

        print(result)

        questions = [
            "How many annual leaves are allowed?",
            "How many sick leaves do employees receive?",
            "Can employees work remotely?",
            "What are the office working hours?"
        ]

        for question in questions:

            print("\nQuestion:", question)

            results = retriever.retrieve(
                question,
                top_k=3,
                threshold=0.35
            )

            for index, result in enumerate(
                results,
                start=1
            ):

                print(f"\nResult {index}")

                print("Source:", result["source"])

                print("Page:", result["page"])

                print("Score:", result["score"])

                print("Content:", result["text"])

        assert retriever.get_total_chunks() > 0

        assert retriever.retrieve("") == []

        print("\nRetriever smoke tests passed.")