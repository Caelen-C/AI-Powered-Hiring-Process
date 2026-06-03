from docx import Document
import pdfplumber
import filetype
from openai import OpenAI
import os
from dotenv import load_dotenv
import re
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.package import OpcPackage
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
import io
import fitz
import spacy
import json

load_dotenv()  # Load environment variables from the .env file

# API key for LLM service
api_key = os.getenv('DEEPSEEK_API_KEY')

# Load NLP model for entity extraction
try:
    nlp = spacy.load("en_core_web_lg")
except:
    # If model not installed, provide instructions
    print("Please install the spaCy model: python -m spacy download en_core_web_lg")
    nlp = None

# Extract regular text from PDF
def extract_pdf_text(file_name):
    text = ""
    with pdfplumber.open(file_name) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

# Extract images from PDF and run OCR
def extract_pdf_images_ocr(file_name):
    text = ""
    doc = fitz.open(file_name)
    for page_index in range(len(doc)):
        page = doc.load_page(page_index)
        images = page.get_images(full=True)
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image = Image.open(io.BytesIO(image_bytes))
            ocr_text = pytesseract.image_to_string(image)
            text += ocr_text + "\n"
    return text

# Extract text from DOCX
def extract_docx_text(file_name):
    doc = Document(file_name)
    return "\n".join(para.text for para in doc.paragraphs)

# Extract images from DOCX and run OCR
def extract_docx_images_ocr(file_name):
    doc = Document(file_name)
    text = ""
    rels = doc.part.rels
    for rel in rels:
        if rels[rel].reltype == RT.IMAGE:
            image_data = rels[rel]._target.blob
            image = Image.open(io.BytesIO(image_data))
            ocr_text = pytesseract.image_to_string(image)
            text += ocr_text + "\n"
    return text

# Unified text extractor
def extract_text_from_file(file_name):
    file = filetype.guess(file_name)
    if file is None:
        return "Unknown file type."

    if file.mime == "application/pdf":
        return extract_pdf_text(file_name) + extract_pdf_images_ocr(file_name)
    elif file.mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return extract_docx_text(file_name) + extract_docx_images_ocr(file_name)
    else:
        return "Unsupported file type."

# New function to extract key potential indicators from resume text
def extract_potential_indicators(resume_text):
    """
    Extract key components that indicate candidate potential from resume text.
    Focus on the critical components identified rather than complete section extraction.
    """
    # Initialize potential indicators structure
    potential = {
        "skills": {
            "technical": [],
            "soft": [],
            "certifications": []
        },
        "experience_progression": {
            "companies": [],
            "roles": [],
            "duration": [],
            "achievements": []
        },
        "project_accomplishments": [],
        "education": {
            "degrees": [],
            "institutions": [],
            "continuous_learning": []
        },
        "problem_solving": [],
        "communication_quality": None,  # Will be assessed by LLM
        "cultural_fit": []
    }
    
    if nlp is None:
        return potential
    
    # Process text with NLP
    doc = nlp(resume_text)
    
    # Extract skills (technical and soft)
    tech_skills = ["python", "java", "javascript", "react", "angular", "vue", "node", "sql", 
                  "aws", "azure", "docker", "kubernetes", "tensorflow", "pytorch", "machine learning",
                  "data analysis", "excel", "tableau", "power bi", "statistics", "r", "c++", "c#", 
                  "php", "ruby", "go", "rust", "scala", "swift", "kotlin", "flutter", "mobile", 
                  "web development", "cloud", "devops", "agile", "scrum", "jira", "git"]
    
    soft_skills = ["communication", "leadership", "teamwork", "problem solving", "critical thinking",
                  "time management", "project management", "analytical", "creativity", "adaptability",
                  "negotiation", "conflict resolution", "presentation", "mentoring", "coaching"]
    
    # Look for skills in resume
    for skill in tech_skills:
        if re.search(r'\b' + re.escape(skill) + r'\b', resume_text.lower()):
            potential["skills"]["technical"].append(skill)
            
    for skill in soft_skills:
        if re.search(r'\b' + re.escape(skill) + r'\b', resume_text.lower()):
            potential["skills"]["soft"].append(skill)
    
    # Look for certifications
    cert_patterns = [
        r'\b(certified|certification|certificate)\b',
        r'\b[A-Z]{3,5}[-\s]?[0-9]{1,3}\b',  # Patterns like AWS-100, CCNA, etc.
        r'\b(AWS|Microsoft|Google|Oracle|Cisco|CompTIA|PMI|PMP|Scrum|ITIL|CISA|CISM|CISSP)\b'
    ]
    
    for pattern in cert_patterns:
        matches = re.finditer(pattern, resume_text, re.IGNORECASE)
        for match in matches:
            # Get the sentence containing the certification
            start = max(0, match.start() - 50)
            end = min(len(resume_text), match.end() + 50)
            context = resume_text[start:end]
            potential["skills"]["certifications"].append(context.strip())
    
    # Extract organizations (likely employers)
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    unique_orgs = list(set(orgs))  # Remove duplicates
    potential["experience_progression"]["companies"] = unique_orgs[:10]  # Limit to top 10
    
    # Extract job titles (common patterns)
    title_patterns = [
        r'\b(Senior|Lead|Principal|Junior|Associate|Assistant|Director|Manager|Engineer|Developer|Analyst|Specialist|Consultant|Coordinator|Administrator|Architect|Designer|Officer|Executive|Chief|VP|Head of|President)\b[\s\w]+',
        r'\b(Software|Web|Mobile|UI|UX|Data|Product|Project|Program|Business|Sales|Marketing)\s+(Engineer|Developer|Analyst|Manager|Designer)\b'
    ]
    
    for pattern in title_patterns:
        matches = re.finditer(pattern, resume_text)
        for match in matches:
            potential["experience_progression"]["roles"].append(match.group(0).strip())
    
    # Extract date patterns (for duration analysis)
    date_pattern = r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|January|February|March|April|May|June|July|August|September|October|November|December)[\s,]+(20[0-9]{2}|19[0-9]{2})'
    dates = re.findall(date_pattern, resume_text)
    potential["experience_progression"]["duration"] = [f"{month} {year}" for month, year in dates]
    
    # Look for achievement indicators
    achievement_patterns = [
        r'increased[\s\w]+by[\s\w]+[0-9]+%',
        r'reduced[\s\w]+by[\s\w]+[0-9]+%',
        r'saved[\s\w]+(over)?[\s\w]*\$[0-9,]+',
        r'generated[\s\w]+(over)?[\s\w]*\$[0-9,]+',
        r'improved[\s\w]+by[\s\w]+[0-9]+%',
        r'led[\s\w]+(team|project|initiative)',
        r'managed[\s\w]+(team|project|budget)',
        r'awarded',
        r'recognized'
    ]
    
    for pattern in achievement_patterns:
        matches = re.finditer(pattern, resume_text, re.IGNORECASE)
        for match in matches:
            # Get the sentence containing the achievement
            start = max(0, resume_text[:match.start()].rfind('.') + 1)
            end = resume_text.find('.', match.end())
            if end == -1:
                end = len(resume_text)
            
            achievement = resume_text[start:end].strip()
            potential["experience_progression"]["achievements"].append(achievement)
    
    # Extract education information
    edu_patterns = [
        r'\b(Bachelor|Master|PhD|Doctor|BSc|BA|MS|MSc|MBA|BBA|B\.A\.|B\.S\.|M\.A\.|M\.S\.|Ph\.D\.)\b',
        r'\b(University|College|Institute|School)\s+of\s+[\w\s]+\b',
        r'\b(degree|diploma)\s+in\s+[\w\s]+\b'
    ]
    
    for pattern in edu_patterns:
        matches = re.finditer(pattern, resume_text, re.IGNORECASE)
        for match in matches:
            # Get the context around the education match
            start = max(0, match.start() - 50)
            end = min(len(resume_text), match.end() + 50)
            context = resume_text[start:end]
            
            if "degree" in pattern:
                potential["education"]["degrees"].append(context.strip())
            else:
                potential["education"]["institutions"].append(context.strip())
    
    # Extract problem-solving evidence
    problem_patterns = [
        r'solv(ed|ing)',
        r'implement(ed|ing)',
        r'develop(ed|ing)',
        r'design(ed|ing)',
        r'creat(ed|ing)',
        r'establish(ed|ing)',
        r'buil(t|ding)',
        r'architect(ed|ing)',
        r'improv(ed|ing)'
    ]
    
    for pattern in problem_patterns:
        matches = re.finditer(pattern, resume_text, re.IGNORECASE)
        for match in matches:
            # Get the sentence containing the problem-solving indicator
            start = max(0, resume_text[:match.start()].rfind('.') + 1)
            end = resume_text.find('.', match.end())
            if end == -1:
                end = len(resume_text)
            
            problem_solving = resume_text[start:end].strip()
            potential["problem_solving"].append(problem_solving)
    
    # Look for cultural fit indicators
    culture_patterns = [
        r'volunteer(ed|ing)',
        r'contribut(ed|ing)',
        r'communit(y|ies)',
        r'mentor(ed|ing)',
        r'lead(ing)?(\s+a)?\s+team',
        r'collaborat(ed|ing|ion)',
        r'team\s+environment',
        r'cross-functional',
        r'diverse',
        r'inclusion',
        r'values'
    ]
    
    for pattern in culture_patterns:
        matches = re.finditer(pattern, resume_text, re.IGNORECASE)
        for match in matches:
            # Get the sentence containing the cultural fit indicator
            start = max(0, resume_text[:match.start()].rfind('.') + 1)
            end = resume_text.find('.', match.end())
            if end == -1:
                end = len(resume_text)
            
            culture_fit = resume_text[start:end].strip()
            potential["cultural_fit"].append(culture_fit)
    
    # De-duplicate and limit each category to avoid overwhelming amount of data
    for category in ["problem_solving", "cultural_fit"]:
        potential[category] = list(set(potential[category]))[:5]  # Top 5 unique items
    
    potential["skills"]["technical"] = list(set(potential["skills"]["technical"]))
    potential["skills"]["soft"] = list(set(potential["skills"]["soft"]))
    potential["skills"]["certifications"] = list(set(potential["skills"]["certifications"]))[:5]
    potential["experience_progression"]["roles"] = list(set(potential["experience_progression"]["roles"]))[:5]
    potential["education"]["degrees"] = list(set(potential["education"]["degrees"]))[:3]
    potential["education"]["institutions"] = list(set(potential["education"]["institutions"]))[:3]
    
    return potential

def parse_llm_response(cv_rating):
    """
    Improved parser for LLM response that handles various formatting styles
    and extracts all sections more reliably.
    """
    # Extract score/rating
    rating_match = re.search(r"\*\*Rating:\*\*\s*(\d+)(?:/100)?", cv_rating)
    score = int(rating_match.group(1)) if rating_match else None

    # Extract brief overview
    overview_match = re.search(r"\*\*Brief Overview:\*\*\s*(.*?)(?=\*\*|\Z)", cv_rating, re.DOTALL)
    overview = overview_match.group(1).strip() if overview_match else None
    
    # Extract strengths - handling both dash/bullet points and bold formatting
    strengths = []
    strengths_section = re.search(r"\*\*Key Strengths:\*\*(.*?)(?=\*\*Areas|\*\*Skills|\Z)", cv_rating, re.DOTALL)
    if strengths_section:
        strengths_text = strengths_section.group(1).strip()
        # Handle items with bold formatting
        bold_items = re.findall(r"\*\*(.*?):\*\*(.*?)(?=\n\-|\n\*|\Z)", strengths_text, re.DOTALL)
        if bold_items:
            strengths = [f"{item[0]}: {item[1].strip()}" for item in bold_items]
        else:
            # Handle regular bullet points
            strength_items = re.findall(r"[-•*]\s*(.*?)(?=\n[-•*]|\Z)", strengths_text, re.DOTALL)
            if strength_items:
                strengths = [item.strip() for item in strength_items if item.strip()]
            else:
                # Fallback: just split by newlines
                strengths = [s.strip().lstrip('-• *') for s in strengths_text.split('\n') if s.strip()]
    
    # Extract areas for improvement
    improvements = []
    improvements_section = re.search(r"\*\*Areas for Improvement:\*\*(.*?)(?=\*\*Skills|\*\*Recommendation|\Z)", 
                                    cv_rating, re.DOTALL)
    if improvements_section:
        improvements_text = improvements_section.group(1).strip()
        # Handle items with bold formatting
        bold_items = re.findall(r"\*\*(.*?):\*\*(.*?)(?=\n\-|\n\*|\Z)", improvements_text, re.DOTALL)
        if bold_items:
            improvements = [f"{item[0]}: {item[1].strip()}" for item in bold_items]
        else:
            # Handle regular bullet points
            improvement_items = re.findall(r"[-•*]\s*(.*?)(?=\n[-•*]|\Z)", improvements_text, re.DOTALL)
            if improvement_items:
                improvements = [item.strip() for item in improvement_items if item.strip()]
            else:
                # Fallback: just split by newlines
                improvements = [s.strip().lstrip('-• *') for s in improvements_text.split('\n') if s.strip()]
    
    # Extract skills match
    skills_match = None
    skills_match_section = re.search(r"\*\*Skills Match:\*\*\s*(\d+)%", cv_rating)
    if skills_match_section:
        skills_match = int(skills_match_section.group(1))
    
    # Extract recommendation if available
    recommendation = None
    recommendation_section = re.search(r"\*\*Recommendation:\*\*(.*?)(?=\Z)", cv_rating, re.DOTALL)
    if recommendation_section:
        recommendation = recommendation_section.group(1).strip()
    
    return {
        "score": score,
        "overview": overview,
        "strengths": strengths,
        "improvements": improvements,
        "skills_match": skills_match,
        "recommendation": recommendation,
        "full_response": cv_rating
    }

# Enhanced CV rating function using the focused extraction
def get_cv_rating(cv_path, job_desc):
    # Extract text from resume
    resume_text = extract_text_from_file(cv_path)
    
    # Extract key potential indicators
    potential_indicators = extract_potential_indicators(resume_text)
    
    # Format for returning
    return_text_format = '''
    **Rating:** X/100
    **Brief Overview:** Brief assessment of candidate
    **Key Strengths:**
    - Strength 1
    - Strength 2
    - Strength 3
    **Areas for Improvement:**
    - Area 1
    - Area 2
    **Skills Match:** X%
    '''

    # Create the client for the LLM
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    
    # Format the extracted indicators to include in prompt
    indicators_json = json.dumps(potential_indicators, indent=2)
    
    # Create enhanced prompt with the extracted indicators
    prompt = f"""
    I have analyzed a candidate's resume and extracted key indicators of potential:
    
    {indicators_json}
    
    Job Description:
    {job_desc}
    
    Based on these key indicators and the job description, please evaluate the candidate. 
    Give me a rating out of 100, a brief overview in the context of this job,
    3 key strengths, 2 areas for improvement, and a skills match percentage.
    """

    # Get response from LLM
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "You are an experienced hiring manager with expertise in "
             "evaluating candidates based on key potential indicators rather than just matching keywords. "
             "Focus on growth trajectory, skill relevance, problem-solving evidence, and potential cultural fit. "
             f"Provide your evaluation according to this format: {return_text_format}"},
            {"role": "user", "content": prompt},
        ],
        stream=False
    )

    cv_rating = response.choices[0].message.content

    # print('cv rating here: \n', cv_rating)
    extracted_results = parse_llm_response(cv_rating)
    # print('after extracting: \n', extracted_results)

    return extracted_results

# For testing
if __name__ == "__main__":
    cv_path = r'static\uploads\Jane Smith.docx'
    job_desc = """
    Senior Software Engineer
    
    Requirements:
    - 5+ years experience in Python development
    - Experience with web frameworks (Django, Flask)
    - Database design and optimization skills
    - AWS cloud infrastructure experience
    - Strong problem-solving abilities
    - Excellent communication skills
    - Experience leading small teams
    
    Responsibilities:
    - Design and implement scalable applications
    - Lead a team of 3-4 junior developers
    - Work with stakeholders to gather requirements
    - Optimize existing systems for performance
    - Participate in code reviews and mentor junior developers
    """
    
    # Extract raw text
    resume_text = extract_text_from_file(cv_path)
    print("Extracted Text Sample:")
    print(resume_text[:500] + "...\n")
    
    # Extract just the key potential indicators
    print("Extracting Key Potential Indicators...")
    indicators = extract_potential_indicators(resume_text)
    print(json.dumps(indicators, indent=2))
    
    # Get full rating analysis
    print("\nGetting Full CV Rating...")
    result = get_cv_rating(cv_path, job_desc)
    print(f"Score: {result['score']}/100")
    print(f"Skills Match: {result['skills_match']}%")
    print("\nOverview:")
    print(result['overview'])
    
    if result['strengths']:
        print("\nKey Strengths:")
        for strength in result['strengths']:
            print(f"- {strength}")
    
    if result['improvements']:
        print("\nAreas for Improvement:")
        for improvement in result['improvements']:
            print(f"- {improvement}")