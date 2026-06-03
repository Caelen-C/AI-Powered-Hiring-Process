import re

def extract_evaluation(text):
    # Extract overall grade
    grade_match = re.search(r"Overall Grade:\s*(\d+/\d+)", text)
    overall_grade = grade_match.group(1) if grade_match else "Not Found"


    # Extract general feedback (captures everything after "General Feedback:" until the next section)
    feedback_match = re.search(r"\*\*General Feedback:\*\*(.*?)(?:\n###|\Z)", text, re.DOTALL)
    general_feedback = feedback_match.group(1).strip() if feedback_match else "Not Found"

    return overall_grade, general_feedback

# Example input text (the evaluation provided)
evaluation_text = """
### **Overall Grade: 40/100**
**Breakdown:**
- OOP: 4/10
- SQL: 3/10
- Web Dev: 5/10
- **Total:** (4 + 3 + 5) × (100/30) ≈ **40%**

**General Feedback:**
- The candidate demonstrates **basic familiarity** with key concepts but lacks depth in explanations and real-world examples.
- **Strengths:** Awareness of OOP principles, Bootstrap for responsive design.
- **Weaknesses:**
  - No practical examples or measurable outcomes.
  - Answers are overly brief and lack technical detail.
- **Recommendation:**
  - Proceed with caution—this candidate may need **additional training** or mentorship.
  - Consider a follow-up interview to assess problem-solving skills in more depth.
"""

# Extract and print results
grade, feedback = extract_evaluation(evaluation_text)
print(f"Overall Grade: {grade}")
print(f"General Feedback: {feedback}")