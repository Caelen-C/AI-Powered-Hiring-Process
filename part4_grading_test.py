from docx import Document
import pdfplumber
import filetype
from openai import OpenAI
import re
from part2_video_analysis import extract_score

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
# file_path = "Technical_Test_Questions_With_Answer_v2.docx"  # Change this to your file path
# job_desc = "Job_Descriptions.docx"
# extracted_text = extract_text_from_file(file_path)
# job_extracted_text = extract_text_from_file(job_desc)

# Print the extracted text
# print(f"Extracted text:\n{extracted_text}")

def grade_test(data, job_summary):
    #job_description = extract_text_from_file("Job Descriptions.docx")
    return_text_format = '''
    **Rating:**50
    **Brief Overview:**Example overview
    '''
    client = OpenAI(api_key="sk-8a75059d0c384251add5cbcc2499681d", base_url="https://api.deepseek.com")

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "You are a hiring manager. You are to grade the candidate's answers in the context of the job provided in the job description given and provide feedback as a hiring manager would. Be concise and provide answers as specified by the user. Provide the rating from 0-100, 0 if the answer is only non-sensical."
                                        f"Please help to return the answer in this format {return_text_format}"
             },
            {"role": "user", "content": f"""{job_summary} I am hiring with this job description \n " + f""{data} \n This contains both the question and answer. Can you give me a rating out of 100 for this candidate and a brief overview of how the candidate perform in this test?. Only return the rating and the brief overview."""},
        ],
        stream=False
    )

    print(response.choices[0].message.content)

    test_grade = response.choices[0].message.content
    #score = test_grade.split("**Rating:")[1].split("**")[0].strip()
    #overview = test_grade.split("**Brief Overview:**")[1].strip()

    rating_match = re.search(r"\*\*Rating:\*\*\s*(\d+)", test_grade)
    score = int(rating_match.group(1)) if rating_match else None

    # Extract brief overview
    overview_match = re.search(r"\*\*Brief Overview:\*\*\s*(.+)", test_grade, re.DOTALL)
    overview = overview_match.group(1).strip() if overview_match else None


    return score, overview
