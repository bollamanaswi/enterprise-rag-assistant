import re


def clean_text(text):

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def split_sentences(text):

    text = clean_text(text)

    if not text:

        return []

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def split_long_sentence(sentence, chunk_size):

    words = sentence.split()

    chunks = []

    current_words = []

    for word in words:

        candidate = " ".join(
            current_words + [word]
        )

        if len(candidate) <= chunk_size:

            current_words.append(word)

        else:

            if current_words:

                chunks.append(
                    " ".join(current_words)
                )

            current_words = []

            while len(word) > chunk_size:

                chunks.append(word[:chunk_size])

                word = word[chunk_size:]

            if word:

                current_words = [word]

    if current_words:

        chunks.append(
            " ".join(current_words)
        )

    return chunks


def chunk_text(text, chunk_size=500, overlap=100):

    if not 0 <= overlap < chunk_size:

        raise ValueError(
            "Overlap must be smaller than chunk size"
        )

    sentences = split_sentences(text)

    if not sentences:

        return []

    units = []

    for sentence in sentences:

        if len(sentence) > chunk_size:

            units.extend(
                split_long_sentence(
                    sentence,
                    chunk_size
                )
            )

        else:

            units.append(sentence)

    chunks = []

    current_chunk = []

    for unit in units:

        candidate = " ".join(
            current_chunk + [unit]
        )

        if len(candidate) <= chunk_size:

            current_chunk.append(unit)

        else:

            if current_chunk:

                chunks.append(
                    " ".join(current_chunk)
                )

            overlap_units = []

            for previous_unit in reversed(current_chunk):

                candidate_overlap = " ".join(
                    [previous_unit] + overlap_units
                )

                if len(candidate_overlap) <= overlap:

                    overlap_units.insert(
                        0,
                        previous_unit
                    )

                else:

                    break

            while (
                overlap_units
                and len(
                    " ".join(overlap_units + [unit])
                ) > chunk_size
            ):

                overlap_units.pop(0)

            current_chunk = overlap_units + [unit]

    if current_chunk:

        chunks.append(
            " ".join(current_chunk)
        )

    return chunks


def chunk_documents(
    documents,
    chunk_size=500,
    overlap=100
):

    all_chunks = []

    for document in documents:

        chunks = chunk_text(
            document["text"],
            chunk_size,
            overlap
        )

        for chunk_number, chunk in enumerate(
            chunks,
            start=1
        ):

            all_chunks.append({
                "text": chunk,
                "source": document["source"],
                "page": document["page"],
                "chunk_id": chunk_number
            })

    return all_chunks


if __name__ == "__main__":

    sample_text = """
    Employees are entitled to 24 annual paid leaves.
    Employees receive 12 sick leaves every year.
    Employees can work from home two days per week.
    Office working hours are from 9 AM to 6 PM.
    Employees can carry forward a maximum of 10 leaves.
    """

    chunks = chunk_text(
        sample_text,
        chunk_size=120,
        overlap=50
    )

    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(
        chunks,
        start=1
    ):

        print(f"\nChunk {index}:")

        print(chunk)

        print("Characters:", len(chunk))

        assert len(chunk) <= 120

    assert chunks

    assert chunk_text("") == []

    print("\nAll chunking tests passed.")