"""
Section-aware document chunker for DocuBot Pro.

Splits markdown documents at heading boundaries (#, ##, ###) so that
each chunk is semantically self-contained. Each chunk carries its heading
text, making it readable out-of-context and suitable for citation.

Design rationale
----------------
Paragraph splitting (the prototype approach) produces chunks with no
inherent meaning boundary — a paragraph may be the tail of one topic and
the start of another. Heading-based splitting aligns chunks with the
author's own topic divisions, which consistently improves retrieval precision
on structured technical documentation.
"""

import re
from typing import List, Tuple


def chunk_document(filename: str, text: str) -> List[Tuple[str, str]]:
    """
    Split a document into section-level chunks.

    Parameters
    ----------
    filename : str
        The document filename, e.g. "AUTH.md".
    text : str
        Full document text.

    Returns
    -------
    List of (chunk_id, chunk_text) pairs.
        chunk_id   = "FILENAME#section-slug"  — stable, citation-friendly
        chunk_text = heading line + body content for that section
    """
    lines = text.split("\n")
    chunks: List[Tuple[str, str]] = []
    current_heading = "document"
    current_lines: List[str] = []

    for line in lines:
        if re.match(r"^#{1,3}\s+\S", line):
            body = "\n".join(current_lines).strip()
            if body:
                chunks.append((_make_chunk_id(filename, current_heading), body))
            current_heading = re.sub(r"^#+\s*", "", line).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    # Flush the final section
    body = "\n".join(current_lines).strip()
    if body:
        chunks.append((_make_chunk_id(filename, current_heading), body))

    # Fallback: if the document has no headings, return it as one chunk
    if not chunks:
        chunks = [(_make_chunk_id(filename, "full"), text.strip())]

    return chunks


def _make_chunk_id(filename: str, heading: str) -> str:
    """
    Produce a stable, URL-safe chunk identifier.
    Example: "AUTH.md" + "Token Generation" → "AUTH.md#token-generation"
    """
    slug = re.sub(r"\s+", "-", heading.lower().strip())
    slug = re.sub(r"[^a-z0-9\-_]", "", slug)
    slug = slug.strip("-") or "section"
    return f"{filename}#{slug}"
