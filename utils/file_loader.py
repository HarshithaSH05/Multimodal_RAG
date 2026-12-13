import csv
import io
from pathlib import Path

from utils.pdf_parser import extract_pdf_text


def load_file(file):
    """Extract readable text from supported document formats."""
    suffix = Path(file.name).suffix.lower()
    file.seek(0)

    if suffix == ".pdf":
        return extract_pdf_text(file)
    if suffix == ".docx":
        from docx import Document

        document = Document(file)
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        tables = [
            "\n".join(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
            for table in document.tables
        ]
        return "\n\n".join(paragraphs + tables)

    raw = file.read().decode("utf-8-sig", errors="ignore")
    if suffix == ".csv":
        rows = csv.reader(io.StringIO(raw))
        return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
    return raw