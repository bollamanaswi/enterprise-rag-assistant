import json
from pathlib import Path

import faiss
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent

VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"


class VectorStore:

    def __init__(self, dimension=384, storage_dir=VECTOR_STORE_DIR):

        self.dimension = dimension

        self.storage_dir = Path(storage_dir)

        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.index_path = self.storage_dir / "index.faiss"

        self.metadata_path = self.storage_dir / "metadata.json"

        self.index = faiss.IndexFlatIP(dimension)

        self.chunks = []


    def add_documents(self, chunks, embeddings):

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if len(chunks) != len(embeddings):

            raise ValueError(
                "Number of chunks and embeddings must match"
            )

        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:

            raise ValueError(
                "Invalid embedding dimensions"
            )

        self.index.add(embeddings)

        self.chunks.extend(chunks)


    def search(self, query_embedding, top_k=2):

        if self.index.ntotal == 0:

            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index != -1:

                chunk = self.chunks[index]

                results.append({
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "chunk_id": chunk["chunk_id"],
                    "score": float(score)
                })

        return results


    def save(self):

        faiss.write_index(
            self.index,
            str(self.index_path)
        )

        metadata = {
            "dimension": self.dimension,
            "total_chunks": len(self.chunks),
            "chunks": self.chunks
        }

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("Vector store saved successfully.")


    def load(self):

        if not self.index_path.exists():

            return False

        if not self.metadata_path.exists():

            return False

        loaded_index = faiss.read_index(
            str(self.index_path)
        )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        loaded_chunks = metadata["chunks"]

        if metadata["dimension"] != self.dimension:

            raise ValueError(
                "Stored embedding dimension does not match"
            )

        if loaded_index.d != self.dimension:

            raise ValueError(
                "Invalid FAISS index dimension"
            )

        if loaded_index.ntotal != len(loaded_chunks):

            raise ValueError(
                "FAISS index and metadata are inconsistent"
            )

        self.index = loaded_index

        self.chunks = loaded_chunks

        print("Vector store loaded successfully.")

        return True


    def delete_document(self, source):

        indices_to_remove = [
            index
            for index, chunk in enumerate(self.chunks)
            if chunk["source"] == source
        ]

        if not indices_to_remove:

            return 0

        ids = np.asarray(
            indices_to_remove,
            dtype=np.int64
        )

        removed_count = self.index.remove_ids(ids)

        self.chunks = [
            chunk
            for chunk in self.chunks
            if chunk["source"] != source
        ]

        if self.index.ntotal != len(self.chunks):

            raise RuntimeError(
                "FAISS index and metadata are inconsistent"
            )

        self.save()

        return int(removed_count)


    def get_total_chunks(self):

        return self.index.ntotal


    def get_documents(self):

        return sorted({
            chunk["source"]
            for chunk in self.chunks
        })