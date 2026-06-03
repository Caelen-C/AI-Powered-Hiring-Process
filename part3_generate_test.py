from openai import OpenAI
from docx import Document
from part4_grading_test import extract_text_from_file
import json
import os


def generate_test(job_summary):
    #job_description = extract_text_from_file("Job Descriptions.docx")

    # Define the expected JSON format for the AI response
    questions_json = """{
                "questions": [
                    {
                        "id": 1,
                        "title": "Sample Title",
                        "question": "Sample question"
                    }
                ]
            }"""

    client = OpenAI(api_key="sk-8a75059d0c384251add5cbcc2499681d", base_url="https://api.deepseek.com")

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a hiring manager. You are to generate test questions for the candidate in the context of the job provided in the job description given. Be concise and provide answers as specified by the user."},
                {"role": "user",
                 "content": "This is the job description for hiring. Job Descriptions: " + job_summary + "\n Can you generate three technical questions for the interview? Generate it as a string in this format: " + questions_json + "\n Only return the json response will do."}
            ],
            stream=False
        )

        # Ensure response is valid
        if not response or not response.choices or not response.choices[0].message.content:
            print("Error: API returned an empty response.")
            return

        api_response = response.choices[0].message.content.strip()

        # Clean JSON response (remove markdown formatting)
        api_response = api_response.replace("```json", "").replace("```", "").strip()

        print("API Response:\n", api_response)  # Debugging: Print the response

        # Parse JSON response safely
        data = json.loads(api_response)

        return data
    except json.JSONDecodeError as e:
        print(f"JSON Parsing Error: {e}")
        print("Raw API response:", api_response)
    except Exception as e:
        print(f"An error occurred: {e}")
#         print(data)
#         # Ensure expected structure exists
#         if "questions" not in data:
#             print("Error: The API response does not contain 'questions'.")
#             return
#
#         # Create a new Word document
#         doc = Document()
#         doc.add_heading('Technical Test Questions', level=1)
#
#         # Loop through the questions and add them to the document
#         for item in data["questions"]:
#             doc.add_heading(f'Question {item["id"]}: {item["title"]}', level=2)
#             doc.add_paragraph(item["question"])
#
#         # Save the document
#         doc.save("Technical_Test_Questions.docx")
#
#         print("Document created successfully: Technical_Test_Questions.docx")
#
#     except json.JSONDecodeError as e:
#         print(f"JSON Parsing Error: {e}")
#         print("Raw API response:", api_response)
#     except Exception as e:
#         print(f"An error occurred: {e}")
#
#
# # Run the function
# generate_test()

if __name__ == "__main__":
    jobs = [
        """Title: Software Developer
            Job Description: As our Software Developer, you will be part of a dynamic team responsible for designing, developing, and maintaining cutting-edge clinic software and web services. Your efforts will directly enhance patient care, streamline logistics, and optimize operations. We understand the value of training and mentorship, so if you bring enthusiasm and problem-solving skills, we’ll help you build up the rest.As our Software Developer, you will be part of a dynamic team responsible for designing, developing, and maintaining cutting-edge clinic software and web services. Your efforts will directly enhance patient care, streamline logistics, and optimize operations. We understand the value of training and mentorship, so if you bring enthusiasm and problem-solving skills, we’ll help you build up the rest.
            Responsibilities: Project Collaboration: Work with project managers and stakeholders to plan and execute development tasks.
            Software Development: Develop, deploy, and maintain robust clinic software, web services, and APIs.
            Innovation & Efficiency: Continuously improve patient care and operational processes at both headquarters and clinic levels.
            Application Support: Tackle challenges from basic troubleshooting to complex technical issues.
            Performance Tuning: Propose strategies to optimize performance and scalability.
            Documentation: Produce technical specs, user manuals, and maintenance guides to support development and operational continuity.
            Agile Methodologies: Adapt to changing priorities, meet project timelines, and communicate effectively within an agile environment.
            Quality Focus: Embrace clean coding practices, rigorous testing, and a mindset of continuous learning.
            Requirements: Educational Background: Bachelor’s Degree in Computer Science, Engineering, or related fields.
            Technical Fundamentals: Basic understanding of Object-Oriented Programming. Experience (or coursework) with ASP.NET, Entity Framework, MVC, C#, VB.NET, JavaScript, AJAX is a plus.
            Web Development: Familiarity with HTML, CSS, responsive design, and cross-browser/device compatibility is advantageous.
            Database Knowledge: Comfortable with SQL.
            Support Availability: Willingness to provide systems support during clinic operational hours.""",
            """Title: Backend Engineer
            Job Description: Design and build scalable backend services and APIs.
            Responsibilities: Implement and maintain scalable APIs.
            Work with PostgreSQL and Redis.
            Ensure security and performance best practices.
            Requirements: Experience with Python (Django or Flask).
            Good database design skills.
            Knowledge of Docker is a plus.
            """,
            """
            Title: Frontend Developer
            Job Description: Join our team to craft visually stunning and highly responsive user interfaces.
            Responsibilities: Develop and maintain React-based web apps.
            Collaborate with designers and backend developers.
            Ensure cross-browser compatibility and responsiveness.
            Requirements: 2+ years experience with React.js.
            Strong understanding of HTML/CSS/JavaScript.
            Familiar with Git and RESTful APIs.
            """
    ]
    for job in jobs:
        generate_test(job)

# sample output
# DATA 
# {'questions': 
# [{'id': 1, 'title': 'React State Management', 'question': "Can you explain the difference between React's useState and useReducer hooks? When would you choose one over the other?"},
#  {'id': 2, 'title': 'CSS Responsiveness', 'question': 'How would you ensure a web application is fully responsive across different devices? Describe the techniques or frameworks you would use.'},
#  {'id': 3, 'title': 'API Integration', 'question': 'How do you handle errors when fetching data from a RESTful API in a React application? Provide a code example if possible.'}]}