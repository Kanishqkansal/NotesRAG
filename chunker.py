def is_heading(line, body_size):

    text = line["text"].strip()

    if not text:
        return False

    if len(text.split()) > 10:
        return False

    if text.endswith((".", "?", "!")):
        return False

    large_font = line["size"] > body_size + 1

    return large_font or line["bold"]


def create_chunks(pages, chunk_size=100, overlap=20):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []

    current_heading = "General"

    def save_section(text, heading, page):

        words = text.split()

        if not words:
            return

        step = chunk_size - overlap

        for i in range(0, len(words), step):

            content = " ".join(
                words[i:i + chunk_size]
            )

            chunks.append({
                "text": f"Section: {heading}\n{content}",
                "section": heading,
                "page": page["page"],
                "source": page["source"]
            })

            if i + chunk_size >= len(words):
                break

    for page in pages:

        section_text = []

        body_size = page["body_font_size"]

        for line in page["lines"]:

            text = line["text"]

            if is_heading(line, body_size):

                save_section(
                    "\n".join(section_text),
                    current_heading,
                    page
                )

                current_heading = text

                section_text = []

            else:

                section_text.append(text)

        save_section(
            "\n".join(section_text),
            current_heading,
            page
        )

    return chunks