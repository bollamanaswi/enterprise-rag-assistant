import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.rag_pipeline import RAGPipeline
from app.llm import FALLBACK_ANSWER


BASE_DIR = Path(__file__).resolve().parent.parent

TEST_PDF = (
    BASE_DIR
    / "data"
    / "documents"
    / "employee_policy.pdf"
)


class TestRAGPipeline(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.pipeline = RAGPipeline(
            storage_dir=self.temp_dir.name
        )


    def require_test_pdf(self):

        if not TEST_PDF.exists():

            self.skipTest(
                "employee_policy.pdf is not available."
            )


    def test_empty_knowledge_base(self):

        result = self.pipeline.ask(
            "What is the leave policy?"
        )

        self.assertEqual(
            result["answer"],
            FALLBACK_ANSWER
        )

        self.assertEqual(
            result["sources"],
            []
        )


    def test_document_ingestion(self):

        self.require_test_pdf()

        result = self.pipeline.add_document(
            TEST_PDF
        )

        self.assertEqual(
            result["status"],
            "success"
        )

        self.assertGreater(
            self.pipeline.get_total_chunks(),
            0
        )


    def test_duplicate_document(self):

        self.require_test_pdf()

        self.pipeline.add_document(
            TEST_PDF
        )

        result = self.pipeline.add_document(
            TEST_PDF
        )

        self.assertEqual(
            result["status"],
            "duplicate"
        )


    def test_document_deletion(self):

        self.require_test_pdf()

        self.pipeline.add_document(
            TEST_PDF
        )

        result = self.pipeline.delete_document(
            TEST_PDF.name
        )

        self.assertEqual(
            result["status"],
            "success"
        )

        self.assertEqual(
            self.pipeline.get_total_chunks(),
            0
        )


    def test_persistent_storage(self):

        self.require_test_pdf()

        self.pipeline.add_document(
            TEST_PDF
        )

        restored_pipeline = RAGPipeline(
            storage_dir=self.temp_dir.name
        )

        self.assertEqual(
            restored_pipeline.get_documents(),
            self.pipeline.get_documents()
        )

        self.assertEqual(
            restored_pipeline.get_total_chunks(),
            self.pipeline.get_total_chunks()
        )


    @patch("app.rag_pipeline.generate_answer")
    def test_question_answering(self, mock_answer):

        self.require_test_pdf()

        self.pipeline.add_document(
            TEST_PDF
        )

        mock_answer.return_value = (
            "Employees receive 24 annual paid leaves. "
            "[Source 1]"
        )

        result = self.pipeline.ask(
            "How many annual paid leaves do employees receive?",
            threshold=0.0
        )

        self.assertIn(
            "24",
            result["answer"]
        )

        self.assertTrue(
            result["sources"]
        )

        mock_answer.assert_called_once()


if __name__ == "__main__":

    unittest.main()