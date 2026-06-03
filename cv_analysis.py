from docx import Document
import pdfplumber
import filetype
 
# Function to extract text from PDF
def extract_pdf_text(file_name):
    text = ""
    with pdfplumber.open(file_name) as pdf:
        for page in pdf.pages:
            text += page.extract_text()
    return text
 
# Function to extract text from DOCX
def extract_docx_text(file_name):
    doc = Document(file_name)
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text
 
# Main function to check file type and return extracted text
def extract_text_from_file(file_name):
    file = filetype.guess(file_name)
    if file is None:
        return "Unknown file type or unable to detect file type."
 
    # Extract text based on file type
    if file.mime == 'application/pdf':
        return extract_pdf_text(file_name)
    elif file.mime == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
        return extract_docx_text(file_name)
    else:
        return "Unsupported file type."
 
# Example usage
file_path = "Jane Smith.docx"  # Change this to your file path
extracted_text = extract_text_from_file(file_path)
 
# Print the extracted text
print(f"Extracted text:\n{extracted_text}")
 
 