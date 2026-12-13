from app.retriever import Retriever
from app.llm import generate_answer, FALLBACK_ANSWER


class RAGPipeline:

    def __init__(self, file_path=None, storage_dir=None):

        self.retriever = Retriever(
            file_path=file_path,
            storage_dir=storage_dir
        )


    def add_document(self, file_path):

        return self.retriever.add_document(file_path)


    def delete_document(self, source):

        return self.retriever.delete_document(source)


    def get_documents(self):

        return self.retriever.get_documents()


    def get_total_chunks(self):

        return self.retriever.get_total_chunks()


    def ask(self, question, top_k=3, threshold=0.35):

        question = question.strip()

        if not question:

            return {
                "answer": FALLBACK_ANSWER,
                "sources": []
            }

        results = self.retriever.retrieve(
            question,
            top_k=top_k,
            threshold=threshold
        )

        if not results:

            return {
                "answer": FALLBACK_ANSWER,
                "sources": []
            }

        context_parts = []

        for index, result in enumerate(
            results,
            start=1
        ):

            context_parts.append(
                f"[Source {index}]\n"
                f"Document: {result['source']}\n"
                f"Page: {result['page']}\n"
                f"Content: {result['text']}"
            )

        context = "\n\n".join(context_parts)

        answer = generate_answer(
            question,
            context
        )

        if answer == FALLBACK_ANSWER:

            return {
                "answer": answer,
                "sources": []
            }

        return {
            "answer": answer,
            "sources": results
        }