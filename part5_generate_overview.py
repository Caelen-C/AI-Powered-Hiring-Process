import json
from openai import OpenAI

def generate_overview(job_summary, candidate):
    str_candidate = json.dumps(candidate)

    overall_summary_format = '''{
        "overall_summary": {
            "strengths": [],
            "weaknesses": []
        },
        "recommendation": {
            "decision": "",
            "reason": ""
        }
    }'''

    client = OpenAI(api_key="sk-8a75059d0c384251add5cbcc2499681d", base_url="https://api.deepseek.com")

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a hiring manager. You will be provided the results of three different sections for a candidate, "
                    "which includes CV, interview result, and test results. You are to provide a brief summary of the candidate "
                    "and recommendations on whether to hire her. Provide the response as a JSON response in such a format:\n"
                    f"{overall_summary_format}"
                )
            },
            {
                "role": "user",
                "content": (
                    f"{job_summary}\n\nI am hiring with this job description.\n\n"
                    f"{str_candidate}\n\nThese are the results of the candidate.\n"
                    "Please provide me a brief summary with her strengths and weaknesses and the recommendation in JSON format."
                )
            }
        ],
        stream=False
    )

    overall_summary = response.choices[0].message.content.strip()
    print(overall_summary)
    return overall_summary
