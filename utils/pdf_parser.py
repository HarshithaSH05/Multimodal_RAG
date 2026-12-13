import pymupdf as fitz

def extract_pdf_text(file):
    file.seek(0)  # Ensure the file pointer is at the beginning
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = "\n".join([page.get_text("text", sort=True) for page in doc])
   
    return text
