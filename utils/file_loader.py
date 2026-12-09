from utils.pdf_parser import extract_pdf_text
def load_file(file):
    if file.name.lower().endswith('.pdf'):
        return extract_pdf_text(file)
    return file.read().decode('utf-8', errors='ignore')