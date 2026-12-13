from pathlib import Path
from datetime import datetime
from tempfile import TemporaryDirectory
import shutil

from app.retriever import Retriever


BASE_DIR = Path(__file__).resolve().parent

DOCUMENT_DIR = BASE_DIR / "data" / "documents"

VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"

BACKUP_DIR = BASE_DIR / "data" / "backups"


def rebuild_index():

    print("\n--- REBUILDING KNOWLEDGE BASE ---")

    pdf_files = sorted([
        file_path
        for file_path in DOCUMENT_DIR.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() == ".pdf"
    ])

    if not pdf_files:

        print("No PDF documents found.")

        return

    print("Documents found:", len(pdf_files))

    with TemporaryDirectory(
        dir=BASE_DIR / "data"
    ) as temporary_dir:

        retriever = Retriever(
            storage_dir=temporary_dir
        )

        for file_path in pdf_files:

            print(f"\nIndexing: {file_path.name}")

            result = retriever.add_document(
                file_path
            )

            print(
                "Chunks added:",
                result["chunks_added"]
            )

        if retriever.get_total_chunks() == 0:

            raise RuntimeError(
                "Rebuild produced an empty index."
            )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        backup_path = BACKUP_DIR / timestamp

        BACKUP_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        if VECTOR_STORE_DIR.exists():

            shutil.copytree(
                VECTOR_STORE_DIR,
                backup_path
            )

            print("\nBackup created:", backup_path)

        VECTOR_STORE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        try:

            shutil.copy2(
                Path(temporary_dir) / "index.faiss",
                VECTOR_STORE_DIR / "index.faiss"
            )

            shutil.copy2(
                Path(temporary_dir) / "metadata.json",
                VECTOR_STORE_DIR / "metadata.json"
            )

            restored_retriever = Retriever(
                storage_dir=VECTOR_STORE_DIR
            )

            assert (
                restored_retriever.get_total_chunks()
                == retriever.get_total_chunks()
            )

            assert (
                restored_retriever.get_documents()
                == retriever.get_documents()
            )

        except Exception:

            if backup_path.exists():

                shutil.rmtree(VECTOR_STORE_DIR)

                shutil.copytree(
                    backup_path,
                    VECTOR_STORE_DIR
                )

                print("Previous index restored.")

            raise

        print("\n--- REBUILD COMPLETED ---")

        print(
            "Total documents:",
            retriever.get_documents()
        )

        print(
            "Document count:",
            len(retriever.get_documents())
        )

        print(
            "Total chunks:",
            retriever.get_total_chunks()
        )

        print("\nKnowledge base rebuilt successfully.")


if __name__ == "__main__":

    rebuild_index()