import pymupdf
from collections import Counter


def load_pdf(path):

    pages = []
    font_sizes = Counter()

    with pymupdf.open(path) as doc:

        for i, page in enumerate(doc):

            data = page.get_text(
                "dict",
                sort=False,
                flags=pymupdf.TEXTFLAGS_TEXT
            )

            lines = []

            for block in data["blocks"]:

                if block["type"] != 0:
                    continue

                for line in block["lines"]:

                    spans = line["spans"]

                    text = "".join(
                        span["text"] for span in spans
                    ).strip()

                    if not text:
                        continue

                    size = max(
                        span["size"] for span in spans
                    )

                    bold = all(
                        (span["flags"] & 16)
                        or "bold" in span["font"].lower()
                        for span in spans
                        if span["text"].strip()
                    )

                    for span in spans:

                        font_sizes[round(span["size"], 1)] += (
                            len(span["text"].strip())
                        )

                    lines.append({
                        "text": text,
                        "size": size,
                        "bold": bold
                    })

            pages.append({
                "page": i + 1,
                "source": str(path),
                "text": "\n".join(
                    line["text"] for line in lines
                ),
                "lines": lines
            })

    body_size = (
        font_sizes.most_common(1)[0][0]
        if font_sizes else 11
    )

    for page in pages:
        page["body_font_size"] = body_size

    return pages