"""Turn an uploaded contract (PDF or .txt) into plain text for the pipeline.

PDF text comes out as one line per printed line, with no blank lines between
paragraphs. src/chunking.py splits on blank lines, so we put a blank line back
where a paragraph most likely ends (a line ending in . : or ; followed by a line
that starts a new sentence or section). Short paragraphs are merged again by the
chunker, so splitting a little too often does no harm.

Scanned PDFs (pictures of pages) have no text layer; pdf_to_text returns almost
nothing for them and the app says so.
"""
import io
import re

_NEW_PARA = re.compile(r"^(\(?[0-9ivxlcA-Z]{1,6}[.)]|[A-Z\"“(]|Section|SECTION|ARTICLE|Article)")


def tidy(text):
    """Fix line breaks so paragraphs are separated by a blank line."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t ]+", " ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    out = []
    for i, ln in enumerate(lines):
        out.append(ln)
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if ln and nxt and ln[-1] in ".:;" and _NEW_PARA.match(nxt):
            out.append("")
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def pdf_to_text(data: bytes):
    """Return (text, number_of_pages)."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return tidy("\n\n".join(pages)), len(pages)


def file_to_text(name: str, data: bytes):
    """PDF or plain text upload -> (text, pages or None)."""
    if name.lower().endswith(".pdf"):
        return pdf_to_text(data)
    return tidy(data.decode("utf-8", errors="ignore")), None
