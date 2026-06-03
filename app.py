from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
import subprocess
import os
from part1_cv_rating import get_cv_rating
from part2_video_analysis import get_interview_rating, convert_webm_to_mp4
import threading
import time
from part3_generate_test import generate_test
from part4_grading_test import grade_test
from part5_generate_overview import generate_overview
from test_extract_resp import extract_evaluation
from spoof_mod.spoof_mod.part7_anti_spoofing import spoof_video
from open_face.output.shifty_eyes_tracking import shifty_subprocess
from werkzeug.middleware.proxy_fix import ProxyFix
import json
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta, timezone
from functools import wraps
from sqlalchemy.dialects.sqlite import JSON



app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.secret_key = "your_secret_key"
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///proctored_test.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Models
class BaseModel(db.Model):
    __abstract__ = True  # prevents SQLAlchemy from creating a table for this class

    def __repr__(self):
        fields = []
        for attr in self.__table__.columns:
            value = getattr(self, attr.name)
            fields.append(f"{attr.name}={repr(value)}")
        return f"<{self.__class__.__name__}({', '.join(fields)})>"
    
    def to_dict(self, include_relationships=False):
        result = {}
        for column in self.__table__.columns:
            value = getattr(self, column.name)

            # Convert datetimes to ISO 8601 strings for JSON compatibility
            if isinstance(value, datetime.datetime):
                value = value.isoformat()

            result[column.name] = value

        # Optional: include related models (one-to-many)
        if include_relationships:
            for relationship in self.__mapper__.relationships:
                related_value = getattr(self, relationship.key)
                if related_value is None:
                    result[relationship.key] = None
                elif isinstance(related_value, list):
                    result[relationship.key] = [item.to_dict() for item in related_value]
                else:
                    result[relationship.key] = related_value.to_dict()

        return result

class User(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    role = db.Column(db.String(20), default='student')  # student or teacher
    tests = db.relationship('Test', backref='creator', lazy=True)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
        
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Test(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.Integer, db.ForeignKey('job.id'), nullable=False)
    title = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    duration_minutes = db.Column(db.Integer, default=60)
    creator_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    questions = db.relationship('Question', backref='test', lazy=True, cascade='all, delete-orphan')
    attempt = db.relationship("TestAttempt", backref='attempt', lazy=True)

class Question(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    test_id = db.Column(db.Integer, db.ForeignKey('test.id'), nullable=False)
    title = db.Column(db.Text, nullable=False)
    question_text = db.Column(db.Text, nullable=False)
    question_type = db.Column(db.String(20), default='text')  # multiple_choice, text, etc.
    options = db.relationship('Option', backref='question', lazy=True, cascade='all, delete-orphan')
    
class Option(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    question_id = db.Column(db.Integer, db.ForeignKey('question.id'), nullable=False)
    option_text = db.Column(db.Text, nullable=False)
    is_correct = db.Column(db.Boolean, default=False)

class TestAttempt(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    test_id = db.Column(db.Integer, db.ForeignKey('test.id'), nullable=False)
    application_id = db.Column(db.Integer, db.ForeignKey('applications.id'), nullable=False)
    start_time = db.Column(db.DateTime, default=datetime.now(timezone(timedelta(hours=8))))
    end_time = db.Column(db.DateTime)
    is_completed = db.Column(db.Boolean, default=False)
    answers = db.relationship('Answer', backref='attempt', lazy=True, cascade='all, delete-orphan')
    proctoring_events = db.relationship('ProctoringEvent', backref='attempt', lazy=True, cascade='all, delete-orphan')
    
class Answer(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    attempt_id = db.Column(db.Integer, db.ForeignKey('test_attempt.id'), nullable=False)
    question_id = db.Column(db.Integer, db.ForeignKey('question.id'), nullable=False)
    selected_option_id = db.Column(db.Integer, db.ForeignKey('option.id'))
    text_answer = db.Column(db.Text)
    
class ProctoringEvent(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    attempt_id = db.Column(db.Integer, db.ForeignKey('test_attempt.id'), nullable=False)
    event_type = db.Column(db.String(50), nullable=False)  # tab_switch, fullscreen_exit, face_not_detected, etc.
    timestamp = db.Column(db.DateTime, default=datetime.now(timezone(timedelta(hours=8))))
    details = db.Column(db.Text)
    screenshot = db.Column(db.Text)  # Base64 encoded image

class ProctoringSnapshot(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    attempt_id = db.Column(db.Integer, db.ForeignKey('test_attempt.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.now(timezone(timedelta(hours=8))))
    webcam_image = db.Column(db.Text)  # Base64 encoded image
    screen_image = db.Column(db.Text)  # Base64 encoded image

class Job(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    responsibilities = db.Column(db.Text)
    requirements = db.Column(db.Text)
    posted_date = db.Column(db.DateTime, default=datetime.now(timezone(timedelta(hours=8))), nullable=False)
    location = db.Column(db.String(100))
    type = db.Column(db.String(100))
    interview_qn = db.Column(db.String(100))
    company_logo = db.Column(db.String(200))
    config = db.relationship('InterviewConfig', backref='job', lazy=True, cascade="all, delete-orphan")
    test = db.relationship('Test', backref='job', lazy=True, cascade="all, delete-orphan", uselist=False)
    applications = db.relationship('Applications', backref='job', lazy=True)

class InterviewConfig(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.Integer, db.ForeignKey('job.id'), nullable=False)
    cv_weightage = db.Column(db.Float)
    interview_weightage = db.Column(db.Float)
    test_weightage = db.Column(db.Float)

class Applications(BaseModel):
    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.Integer, db.ForeignKey('job.id'), nullable=False)
    name = db.Column(db.String(100))
    email = db.Column(db.String(100))
    phone_number = db.Column(db.String(100))

    cv_score = db.Column(db.Float)
    cv_overview = db.Column(db.Text)
    cv_strengths = db.Column(db.JSON)
    cv_improvements = db.Column(db.JSON)
    cv_recommendation = db.Column(db.Text)
    cv_skills_match = db.Column(db.Text)  # or db.JSON if it's a list
    resume_path = db.Column(db.String(100))

    interview_feedback = db.Column(db.Text)
    interview_score = db.Column(db.Float)
    interview_path = db.Column(db.String(100))

    test_feedback = db.Column(db.Text)
    test_score = db.Column(db.Float)
    test_attempt = db.relationship('TestAttempt', backref='application', lazy=True, uselist=False, cascade='all, delete-orphan')

    overall_score = db.Column(db.Float)
    overall_overview = db.Column(db.Text)
    overall_strengths = db.Column(db.Text)
    overall_weaknesses = db.Column(db.Text)
    recommendation_decision = db.Column(db.Text)
    recommendation_reason = db.Column(db.Text)


# Ensure upload folder exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Authentication decorators
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def teacher_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        user = User.query.get(session['user_id'])
        if user.role != 'teacher':
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function


processing_status = {}

def process_vid_async(app, filepath, question, task_id, applicantId):
    """
    Process video interview in background thread with proper app context
    and database session handling.
    """
    with app.app_context():
        try:
            app.logger.info(f'Starting video processing for task {task_id}')
            
            # 1. Process the video (CPU-intensive work outside session)
            confidence_score, overview = get_interview_rating(filepath, question)
            
            # 2. Update processing status (in-memory dict)
            processing_status[task_id] = {
                'interview_score': confidence_score,
                'interview_overview': overview,
                'status': 'completed'
            }
            
            # 3. Database operations with new session
            with app.app_context():
                try:
                    application = Applications.query.filter_by(id=applicantId).first()
                    if application:
                        application.interview_score = confidence_score
                        application.interview_feedback = overview
                        db.session.commit()
                        app.logger.info(f'Successfully updated application {applicantId}')
                    else:
                        app.logger.error(f'Application {applicantId} not found')
                except Exception as db_error:
                    db.session.rollback()
                    app.logger.error(f'Database error: {str(db_error)}')
                    processing_status[task_id]['status'] = 'failed'
                    
        except Exception as e:
            app.logger.error(f'Video processing failed: {str(e)}')
            processing_status[task_id] = {
                'status': 'failed',
                'error': str(e)
            }
        finally:
            # Ensure cleanup if needed
            pass

def get_color(score):
    if score < 50:
        return "bg-danger"     # red
    elif score < 75:
        return "bg-warning"    # yellow
    else:
        return "bg-success"    # green

@app.route('/cv/<int:job_id>', methods=['GET', 'POST'])
def cv_analysis(job_id):
    jobs = session.get('jobs')
    print(str(job_id))
    current_job = next((job for job in jobs if job['id'] == job_id), None)
    desc_str = current_job['description']
    res_str = '\n'.join(current_job['responsibilities'])
    req_str = '\n'.join(current_job['requirements'])
    job_summary = f"Title: {current_job['title']}\nJob Description: {desc_str}\nResponsibilities: {res_str}\nRequirements: {req_str}"
    print(job_summary)

    if request.method == 'GET':
        jobs = session.get('jobs')
        print(str(job_id))
        current_job = next((job for job in jobs if job['id'] == job_id), None)
        desc_str = current_job['description']
        res_str = '\n'.join(current_job['responsibilities'])
        req_str = '\n'.join(current_job['requirements'])
        job_summary = f"Title: {current_job['title']}\nJob Description: {desc_str}\nResponsibilities: {res_str}\nRequirements: {req_str}"
        session['job_summary'] = job_summary
        print(job_summary)
        # return render_template('index.html', job=current_job)

        job = Job.query.filter_by(id=job_id).first()
        
        return render_template('index.html', job=job)

    if request.method == 'POST':
        cv = request.files['cv']
        
        if cv:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], cv.filename)
            cv.save(filepath)

            cv_rating = get_cv_rating(filepath, job_summary)
            # session['cv_rating'] = cv_rating['score']
            # session['cv_overview'] = cv_rating['overview']
            # session['cv_strengths'] = cv_rating['strengths']
            # session['cv_improvements'] = cv_rating['improvements']
            # session['cv_recommendation'] = cv_rating['recommendation']
            # session['cv_skills_match'] = cv_rating['skills_match']

            applicantId = session["applicant_id"]
            session['job_id'] = job_id

            application = Applications.query.filter_by(id=applicantId).first()
            application.resume_path = filepath
            application.cv_score = cv_rating['score']
            application.cv_overview = cv_rating['overview']
            application.cv_strengths = cv_rating['strengths']
            application.cv_improvements = cv_rating['improvements']
            application.cv_recommendation = cv_rating['recommendation']
            application.cv_skills_match = cv_rating['skills_match']

            db.session.commit()

            if float(cv_rating["score"]) > 60:
                session['cv_passed'] = True
                return redirect(url_for('liveness'))
            else:
                return redirect(url_for('pending_page'))

    return render_template("index.html")

@app.route('/liveness')
def liveness():
    return render_template('liveness_test.html')

@app.route('/interview')
def interview():
    if not session.get('cv_passed'):
        return redirect(url_for("cv_analysis"))
    return render_template('interview.html', question='Please introduce yourself and explain why you are a good fit for the role.')

@app.route('/upload_video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:  # Check if the 'video' file is in the request
        app.logger.info('vid not found')
        return 'No video file uploaded', 400
    
    video = request.files['video']  # Access the uploaded video file
    if video.filename == '':  # If no file was selected
        app.logger.info('where da vid')
        return 'No selected file', 400
    
    applicantId = session['applicant_id']
    application = Applications.query.filter_by(id=applicantId).first()

    # Save the file to a location on the server
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'{application.id}_interview.webm')
    video.save(filepath)
    app.logger.info('vid saved')
    convert_webm_to_mp4(filepath, "video.mp4")

    application.interview_path = filepath
    db.session.commit()

    task_id = str(time.time())
    processing_status[task_id] = 'processing'
    question = 'Please introduce yourself and explain why you are a good fit for the role.'

    # global spoof_video_thread
    thread = threading.Thread(target=process_vid_async, args=(app, filepath, question, task_id, application.id))
    # spoof_video_thread = threading.Thread(target=spoof_video, args=("video.mp4", "./resources/anti_spoof_models", 0))

    thread.start()
    # spoof_video_thread.start()

    session['task_id'] = task_id

    return redirect(url_for('loading_page'))

@app.route('/loading')
def loading_page():

    return render_template('vid_analysis_pending.html')

@app.route('/check_status')
def check_status():

    task_id = session.get('task_id')
    if not task_id or task_id not in processing_status:
        return jsonify({"status": 'error'})
    
    result = processing_status[task_id]

    # if result == 'processing' or spoof_video_thread.is_alive():
    if result == 'processing':
        return jsonify({'status': 'processing'})
    else:
        return jsonify({'status': "done", 'score': result.get('interview_score', 'Score not available!')})


# Separate function to create dashboard data
def create_dashboard_data(applicant_id):
    """
    Creates and stores dashboard data for a given applicant.
    Returns True if successful, False otherwise.
    """
    try:
        applicant = Applications.query.filter_by(id=applicant_id).first()
        if not applicant:
            print(f"No applicant found with id: {applicant_id}")
            return False

        # Build job summary
        desc_str = applicant.job.description
        res_str = '\n'.join(applicant.job.responsibilities)
        req_str = '\n'.join(applicant.job.requirements)
        job_summary = f"Title: {applicant.job.title}\nJob Description: {desc_str}\nResponsibilities: {res_str}\nRequirements: {req_str}"
        
        print('Processing candidate details...')
        cv_score = applicant.cv_score
        cv_overview = applicant.cv_overview
        print(f"CV Rating: {cv_score} \nCV Overview: {cv_overview}")

        interview_score = applicant.interview_score
        interview_overview = applicant.interview_feedback
        print(f"Interview rating: {interview_score} \nInterview Overview: {interview_overview}")

        test_rating = applicant.test_score
        test_overview = applicant.test_feedback
        print(f"Test score: {test_rating} \nTest Overview: {test_overview}")

        # Ensure we have numeric values for scores
        try:
            scores = {
                "cv": int(cv_score),
                "interview": int(interview_score),
                "test": int(test_rating)
            }
        except (ValueError, TypeError):
            print("Error converting scores to integers")
            return False

        # Get weights from config
        existing_config = InterviewConfig.query.filter_by(job_id=applicant.job_id).first()
        if not existing_config:
            print(f"No interview config found for job_id: {applicant.job_id}")
            return False
            
        cv_weight = existing_config.cv_weightage
        interview_weight = existing_config.interview_weightage
        tech_weight = existing_config.test_weightage

        # Calculate overall score
        weighted_sum = (
            scores["cv"] * cv_weight / 100 +
            scores["interview"] * interview_weight / 100 +
            scores["test"] * tech_weight / 100
        )
        overall_score = round(weighted_sum)
        print("Overall Weighted Score:", overall_score)

        # Prepare candidate data for overview generation
        candidate = {
            "cv_feedback": cv_overview,
            "cv_score": scores["cv"],
            "cv_color": get_color(scores["cv"]),
            "cv_strengths": applicant.cv_strengths,
            "cv_improvements": applicant.cv_improvements,
            "cv_recommendation": applicant.cv_recommendation,
            "cv_skills_match": applicant.cv_skills_match,
            "interview_feedback": interview_overview,
            "interview_score": scores["interview"],
            "interview_color": get_color(scores["interview"]),
            "tech_feedback": test_overview,
            "tech_score": scores["test"],
            "tech_color": get_color(scores["test"]),
            "overall_score": overall_score
        }

        # Generate overview
        response = generate_overview(job_summary, candidate)
        new_response = response.replace("```", "")
        overall_summary = new_response.replace("json", "")
        
        try:
            summary = json.loads(overall_summary)
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            print(f"JSON string was: {overall_summary}")
            return False

        # Update applicant with dashboard data
        applicant.overall_score = overall_score
        applicant.overall_strengths = json.dumps(summary["overall_summary"]["strengths"])
        applicant.overall_weaknesses = json.dumps(summary["overall_summary"]["weaknesses"])
        applicant.recommendation_decision = summary["recommendation"]["decision"]
        applicant.recommendation_reason = summary["recommendation"]["reason"]

        db.session.commit()
        print('Dashboard data created and saved successfully')
        return True
        
    except Exception as e:
        print(f"Error creating dashboard data: {e}")
        db.session.rollback()
        return False

# API endpoint to create dashboard data
@app.route('/api/create_dashboard/<int:applicant_id>', methods=['POST'])
def api_create_dashboard(applicant_id):
    """
    API endpoint to create dashboard data for an applicant.
    """
    success = create_dashboard_data(applicant_id)
    if success:
        return jsonify({"status": "success", "message": "Dashboard data created successfully"}), 200
    else:
        return jsonify({"status": "error", "message": "Failed to create dashboard data"}), 500

# Modified technical test route
@app.route('/technical_test', methods=['GET', 'POST'])
def technical_test():
    job_id = session["job_id"]

    if request.method == 'POST':
        data = session.get("data", {})
        job_summary = session.get("job_summary")

        # Process answers
        for question in data["questions"]:
            question_id = question["id"]
            question["answer"] = request.form.get(f"answer_{question_id}", "")

        session.modified = True
        print("Updated Questions with Answers:", str(session["data"]))

        # Grade the test
        print("AT POST : " + str(data))
        test_rating, test_overview = grade_test(data, job_summary)
        print('test_rating is ' + str(test_rating))
        print('test_overview is ' + test_overview)
        
        # Save test results
        applicant_id = session["applicant_id"]
        applicant = Applications.query.filter_by(id=applicant_id).first()
        applicant.test_feedback = test_overview
        applicant.test_score = test_rating
        applicant.test_attempt.is_completed = True
        applicant.test_attempt.end_time = datetime.now(timezone(timedelta(hours=8)))
        db.session.commit()

        # Create dashboard data after test completion
        success = create_dashboard_data(applicant_id)
        if not success:
            print("Warning: Failed to create dashboard data")

        return redirect(url_for("pending_page"))

    if request.method == 'GET':
        job_summary = session.get("job_summary")
        data = generate_test(job_summary)
        session["data"] = data

        applicant_id = session["applicant_id"]
        test = Test.query.filter_by(job_id=job_id).first()
        
        attempt = TestAttempt(
            test_id=test.id,
            application_id=applicant_id
        )
        db.session.add(attempt)
        db.session.commit()

        questions = Question.query.filter_by(test_id=test.id).all()
        print("TEST QNS HERE:", questions)

        remaining_seconds = test.duration_minutes * 60

        return render_template("technical_test2.html", questions=questions, attempt=attempt.id, remaining_seconds=remaining_seconds)

# New simplified dashboard route that just renders from DB data
@app.route('/dashboard/<int:applicant_id>', methods=['GET'])
def get_dashboard(applicant_id):
    """
    Renders dashboard using pre-computed data from the database.
    """
    try:
        applicant = Applications.query.filter_by(id=applicant_id).first()
        if not applicant:
            return render_template('dashboard.html', error="Applicant not found")

        # Check if dashboard data exists
        if not applicant.overall_score:
            return render_template('dashboard.html', error="Dashboard data not available. Please complete the assessment process.")

        # Prepare candidate data from database
        candidate = {
            "cv_feedback": applicant.cv_overview,
            "cv_score": int(applicant.cv_score),
            "cv_color": get_color(int(applicant.cv_score)),
            "cv_strengths": applicant.cv_strengths,
            "cv_improvements": applicant.cv_improvements,
            "cv_recommendation": applicant.cv_recommendation,
            "cv_skills_match": applicant.cv_skills_match,

            "interview_feedback": applicant.interview_feedback,
            "interview_score": int(applicant.interview_score),
            "interview_color": get_color(int(applicant.interview_score)),

            "tech_feedback": applicant.test_feedback,
            "tech_score": int(applicant.test_score),
            "tech_color": get_color(int(applicant.test_score)),

            "overall_score": applicant.overall_score,
            "overall_strengths": json.loads(applicant.overall_strengths),
            "overall_weaknesses": json.loads(applicant.overall_weaknesses),
            "recommendation_decision": applicant.recommendation_decision,
            "recommendation_reason": applicant.recommendation_reason,
        }

        # Get proctoring data
        attempt_id = applicant.test_attempt.id
        events = ProctoringEvent.query.filter_by(attempt_id=attempt_id).order_by(ProctoringEvent.timestamp).all()
        snapshots = ProctoringSnapshot.query.filter_by(attempt_id=attempt_id).order_by(ProctoringSnapshot.timestamp).all()

        return render_template("dashboard.html", candidate=candidate, events=events, snapshots=snapshots, job_id=applicant.job_id)
        
    except Exception as e:
        print(f"Error rendering dashboard: {e}")
        return render_template('dashboard.html', error="An error occurred loading the dashboard")

@app.route('/', methods=['GET', 'POST'])
def job_list():
    jobs = [
        {
            'id': 1,
            'title': 'Software Developer',
            'location': 'On-site',
            'type': 'Full-Time',
            'posted_date': 'April 8, 2025',
            'description': 'As our Software Developer, you will be part of a dynamic team responsible for designing, developing, and maintaining cutting-edge clinic software and web services. Your efforts will directly enhance patient care, streamline logistics, and optimize operations. We understand the value of training and mentorship, so if you bring enthusiasm and problem-solving skills, we’ll help you build up the rest.As our Software Developer, you will be part of a dynamic team responsible for designing, developing, and maintaining cutting-edge clinic software and web services. Your efforts will directly enhance patient care, streamline logistics, and optimize operations. We understand the value of training and mentorship, so if you bring enthusiasm and problem-solving skills, we’ll help you build up the rest.',
            'responsibilities': [
                'Project Collaboration: Work with project managers and stakeholders to plan and execute development tasks.',
                'Software Development: Develop, deploy, and maintain robust clinic software, web services, and APIs.',
                'Innovation & Efficiency: Continuously improve patient care and operational processes at both headquarters and clinic levels.',
                'Application Support: Tackle challenges from basic troubleshooting to complex technical issues.',
                'Performance Tuning: Propose strategies to optimize performance and scalability.',
                'Documentation: Produce technical specs, user manuals, and maintenance guides to support development and operational continuity.',
                'Agile Methodologies: Adapt to changing priorities, meet project timelines, and communicate effectively within an agile environment.',
                'Quality Focus: Embrace clean coding practices, rigorous testing, and a mindset of continuous learning.'
            ],
            'requirements': [
                'Educational Background: Bachelor’s Degree in Computer Science, Engineering, or related fields.',
                'Technical Fundamentals: Basic understanding of Object-Oriented Programming. Experience (or coursework) with ASP.NET, Entity Framework, MVC, C#, VB.NET, JavaScript, AJAX is a plus.',
                'Web Development: Familiarity with HTML, CSS, responsive design, and cross-browser/device compatibility is advantageous.',
                'Database Knowledge: Comfortable with SQL.',
                'Support Availability: Willingness to provide systems support during clinic operational hours.'
            ]
        },
        {
            'id': 2,
            'title': 'Backend Engineer',
            'location': 'New York, NY',
            'type': 'Part-Time',
            'posted_date': 'April 3, 2025',
            'description': 'Design and build scalable backend services and APIs.',
            'responsibilities': [
                'Implement and maintain scalable APIs.',
                'Work with PostgreSQL and Redis.',
                'Ensure security and performance best practices.'
            ],
            'requirements': [
                'Experience with Python (Django or Flask).',
                'Good database design skills.',
                'Knowledge of Docker is a plus.'
            ]
        },
        {
            'id': 3,
            'title': 'Frontend Developer',
            'location': 'Remote',
            'type': 'Full-Time',
            'posted_date': 'April 8, 2025',
            'description': 'Join our team to craft visually stunning and highly responsive user interfaces.',
            'responsibilities': [
                'Develop and maintain React-based web apps.',
                'Collaborate with designers and backend developers.',
                'Ensure cross-browser compatibility and responsiveness.'
            ],
            'requirements': [
                '2+ years experience with React.js.',
                'Strong understanding of HTML/CSS/JavaScript.',
                'Familiar with Git and RESTful APIs.'
            ]
        }
    ]
    session['jobs'] = jobs

    return render_template("job_list.html", jobs=jobs)

# end page for applicants
@app.route('/pending')
def pending_page():
    return render_template('pending_page.html')

@app.route('/exam', methods=['GET', 'POST'])
def exam():
    return render_template('exam.html')

@app.route('/log_cheating', methods=['POST'])
def log_cheating():
    user_id = session.get('user_id')
    cheating_event = request.data.decode()
    print(f"User {user_id} cheating: {cheating_event}")
    # Store in DB (e.g., SQLite, PostgreSQL)
    return "Logged", 200

# Enforce time limits
# @app.before_request
# def check_time():
#     if 'start_time' not in session:
#         session['start_time'] = time.time()
#     elif time.time() - session['start_time'] > 3600:  # 1-hour limit
#         return "Time's up!", 403

@app.route('/admin_config', methods=['GET', 'POST'])
def admin_config():
    job_id = session["job_id"]
    if request.method == 'POST':
        # Get the slider values from the form
        cv_weight = request.form.get('cv_weight', type=int)
        interview_weight = request.form.get('interview_weight', type=int)
        tech_weight = request.form.get('tech_weight', type=int)

        # Validate that the weights add up to 100%
        total_weight = cv_weight + interview_weight + tech_weight

        if total_weight != 100:
            flash('Error: Weights must add up to 100%', 'error')
            return redirect(url_for('admin_config'))

        existing_config = InterviewConfig.query.filter_by(job_id=job_id).first()

        if existing_config:
            existing_config.cv_weightage = cv_weight
            existing_config.interview_weightage = interview_weight
            existing_config.test_weightage = tech_weight
        else:
            new_config = InterviewConfig(
                job_id=job_id,
                cv_weightage=cv_weight,
                interview_weightage=interview_weight,
                test_weightage=tech_weight
            )
            db.session.add(new_config)

        db.session.commit()
        print('Configuration saved successfully!', 'success')
        return redirect(url_for('job_list_admin'))

    existing_config = InterviewConfig.query.filter_by(job_id=job_id).first()

    if existing_config:
        cv_weightage = existing_config.cv_weightage
        interview_weightage = existing_config.interview_weightage
        test_weightage = existing_config.test_weightage
    else:
        cv_weightage = 33
        interview_weightage = 33
        test_weightage = 34
    return render_template(
        'admin_config.html',
        cv_weight=cv_weightage,
        interview_weight=interview_weightage,
        tech_weight=test_weightage
    )

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            session['user_id'] = user.id
            return redirect(url_for('job_list_admin'))
        
        return render_template('login.html', error='Invalid credentials')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    return redirect(url_for('login'))

@app.route('/job_list_admin', methods=['GET', 'POST'])
@login_required
def job_list_admin():
    jobs = Job.query.options(
        db.joinedload(Job.test).joinedload(Test.questions)).all()
    applications = Applications.query.count()
    
    processed_jobs = []
    for job in jobs:
        job_data = {
            "id": job.id,
            'title': job.title,
            'description': job.description,
            'responsibilities': json.loads(job.responsibilities),
            'requirements': json.loads(job.requirements),
            'posted_date': job.posted_date,
            'location': job.location,
            'type': job.type,
            'company_logo': job.company_logo,
            "applications_count": len(job.applications),
            'test': {
                'id': job.test.id,
                'questions': [
                    {
                        'title': question.title,
                        'question_text': question.question_text,
                        'id': question.id
                    } 
                    for question in (job.test.questions if job.test else [])
                ]
            } if job.test else None
        }
        processed_jobs.append(job_data)

    return render_template("job_list_admin.html", jobs=processed_jobs, applications=applications)
    
@app.route('/api/regenerate_test_questions/<int:test_id>', methods=["POST"])
def regenerate_test_questions(test_id):
    try:
        test = Test.query.get_or_404(test_id)
        desc_str = test.job.description
        res_str = '\n'.join(test.job.responsibilities)
        req_str = '\n'.join(test.job.requirements)
        job_summary = f"Title: {test.job.title}\nJob Description: {desc_str}\nResponsibilities: {res_str}\nRequirements: {req_str}"
        test_qn = generate_test(job_summary)

        return jsonify({
            'success': True,
            'new_questions': test_qn
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': e
        })
    
@app.route('/api/save_questions/<int:test_id>', methods=['POST'])
def save_questions(test_id):
    data = request.get_json()
    for q in data['questions']:
        question = Question.query.get(q['id'])
        print("QN BEFORE:", question)
        if question:
            question.title = q['title']
            question.question_text = q['question_text']
        print("QN AFTER: ", question)
    db.session.commit()
    return jsonify({'success': True})


@app.route('/candidate_info/<int:job_id>', methods=['GET', 'POST'])
def candidate_info(job_id):
    session['job_id'] = job_id
    if request.method == 'POST':
        data = request.get_json()
        full_name = data.get('full_name')
        email = data.get('email')
        phone = data.get('phone')
        print(full_name+email+phone)
        applicant = Applications(
            job_id=job_id,
            name=full_name,
            email=email,
            phone_number=phone
        )
        db.session.add(applicant)
        db.session.commit()
        print("success fully save")
        app.logger.info("Applicant ID:", applicant.id)
        session['applicant_id'] = applicant.id
        # Process or save the data
        return jsonify({"redirect": url_for('cv_analysis', job_id=job_id)})
    return render_template('candidate_info.html', job_id=job_id)


# Admin routes
# @app.route('/test/create', methods=['GET', 'POST'])
# def create_test():
#     if request.method == 'POST':
#         title = request.form.get('title')
#         description = request.form.get('description')
#         duration = int(request.form.get('duration', 60))
        
#         test = Test(
#             title=title,
#             description=description,
#             duration_minutes=duration,
#             creator_id=session['user_id']
#         )
        
#         db.session.add(test)
#         db.session.commit()
        
#         return redirect(url_for('edit_test', test_id=test.id))
#     return render_template('create_test.html')

# @app.route('/test/<int:test_id>/edit', methods=['GET', 'POST'])
# @teacher_required
# def edit_test(test_id):
#     test = Test.query.get_or_404(test_id)
#     if test.creator_id != session['user_id']:
#         return redirect(url_for('index'))
    
#     if request.method == 'POST':
#         test.title = request.form.get('title')
#         test.description = request.form.get('description')
#         test.duration_minutes = int(request.form.get('duration', 60))
        
#         db.session.commit()
#         return redirect(url_for('index'))
    
#     return render_template('edit_test.html', test=test)

# @app.route('/test/<int:test_id>/question/add', methods=['GET', 'POST'])
# @teacher_required
# def add_question(test_id):
#     test = Test.query.get_or_404(test_id)
#     if test.creator_id != session['user_id']:
#         return redirect(url_for('index'))
    
#     if request.method == 'POST':
#         question_text = request.form.get('question_text')
#         question_type = request.form.get('question_type')
        
#         question = Question(
#             test_id=test_id,
#             question_text=question_text,
#             question_type=question_type
#         )
        
#         db.session.add(question)
#         db.session.commit()
        
#         if question_type == 'multiple_choice':
#             option_texts = request.form.getlist('option_text')
#             correct_option = int(request.form.get('correct_option', 0))
            
#             for i, opt_text in enumerate(option_texts):
#                 option = Option(
#                     question_id=question.id,
#                     option_text=opt_text,
#                     is_correct=(i == correct_option)
#                 )
#                 db.session.add(option)
            
#             db.session.commit()
        
#         return redirect(url_for('edit_test', test_id=test_id))
    
#     return render_template('add_question.html', test=test)

@app.route('/job/<int:job_id>/applications')
def view_test_attempts(job_id):
    test = Test.query.get_or_404(job_id)
    
    attempts = TestAttempt.query.filter_by(test_id=test.id).all()
    return render_template('application_list.html', test=test, attempts=attempts, job_id=job_id)

@app.route('/attempt/<int:attempt_id>/review')
# @teacher_required
def review_attempt(attempt_id):
    attempt = TestAttempt.query.get_or_404(attempt_id)
    test = attempt.test
    
    if test.creator_id != session['user_id']:
        return redirect(url_for('index'))
    
    events = ProctoringEvent.query.filter_by(attempt_id=attempt_id).order_by(ProctoringEvent.timestamp).all()
    snapshots = ProctoringSnapshot.query.filter_by(attempt_id=attempt_id).order_by(ProctoringSnapshot.timestamp).all()
    
    return render_template('review_attempt.html', attempt=attempt, events=events, snapshots=snapshots)

# Applicant routes
@app.route('/test/<int:test_id>/start')
@login_required
def start_test(test_id):
    test = Test.query.get_or_404(test_id)
    user_id = session['user_id']
    
    # Check if there's already an active attempt
    existing_attempt = TestAttempt.query.filter_by(
        test_id=test_id,
        user_id=user_id,
        is_completed=False
    ).first()
    
    if existing_attempt:
        return redirect(url_for('take_test', attempt_id=existing_attempt.id))
    
    # Create a new attempt
    attempt = TestAttempt(
        test_id=test_id,
        user_id=user_id,
        start_time=datetime.now(timezone(timedelta(hours=8)))
    )
    
    db.session.add(attempt)
    db.session.commit()
    
    return redirect(url_for('take_test', attempt_id=attempt.id))

@app.route('/attempt/<int:attempt_id>/take')
@login_required
def take_test(attempt_id):
    attempt = TestAttempt.query.get_or_404(attempt_id)
    
    if attempt.user_id != session['user_id']:
        return redirect(url_for('index'))
    
    if attempt.is_completed:
        return redirect(url_for('index'))
    
    # Calculate time remaining
    elapsed_seconds = (datetime.now(timezone(timedelta(hours=8))) - attempt.start_time).total_seconds()
    total_seconds = attempt.test.duration_minutes * 60
    remaining_seconds = max(0, total_seconds - elapsed_seconds)
    
    if remaining_seconds <= 0:
        # Time's up, automatically submit the test
        attempt.is_completed = True
        attempt.end_time = datetime.now(timezone(timedelta(hours=8)))
        db.session.commit()
        return redirect(url_for('index'))
    
    return render_template(
        'take_test.html',
        attempt=attempt,
        test=attempt.test,
        questions=attempt.test.questions,
        remaining_seconds=remaining_seconds
    )

@app.route('/attempt/<int:attempt_id>/submit', methods=['POST'])
@login_required
def submit_test(attempt_id):
    attempt = TestAttempt.query.get_or_404(attempt_id)
    
    if attempt.user_id != session['user_id'] or attempt.is_completed:
        return redirect(url_for('index'))
    
    # Save answers
    for question in attempt.test.questions:
        if question.question_type == 'multiple_choice':
            selected_option_id = request.form.get(f'question_{question.id}')
            if selected_option_id:
                answer = Answer(
                    attempt_id=attempt_id,
                    question_id=question.id,
                    selected_option_id=int(selected_option_id)
                )
                db.session.add(answer)
        else:  # text question
            text_answer = request.form.get(f'question_{question.id}')
            answer = Answer(
                attempt_id=attempt_id,
                question_id=question.id,
                text_answer=text_answer
            )
            db.session.add(answer)
    
    # Mark attempt as completed
    attempt.is_completed = True
    attempt.end_time = datetime.now(timezone(timedelta(hours=8)))
    
    db.session.commit()
    return redirect(url_for('pending_page'))

# Proctoring API endpoints
@app.route('/api/proctoring/event', methods=['POST'])
# @login_required
def log_proctoring_event():
    data = request.json
    attempt_id = data.get('attempt_id')
    event_type = data.get('event_type')
    details = data.get('details', '')
    screenshot = data.get('screenshot', '')
    
    attempt = TestAttempt.query.get_or_404(attempt_id)
    # if attempt.user_id != session['user_id']:
    #     return jsonify({'error': 'Unauthorized'}), 403
    
    event = ProctoringEvent(
        attempt_id=attempt_id,
        event_type=event_type,
        details=details,
        screenshot=screenshot
    )
    
    db.session.add(event)
    db.session.commit()
    
    return jsonify({'success': True})

@app.route('/api/proctoring/snapshot', methods=['POST'])
# @login_required
def save_proctoring_snapshot():
    data = request.json
    attempt_id = data.get('attempt_id')
    webcam_image = data.get('webcam_image', '')
    screen_image = data.get('screen_image', '')
    
    # attempt = TestAttempt.query.get_or_404(attempt_id)
    # if attempt.user_id != session['user_id']:
    #     return jsonify({'error': 'Unauthorized'}), 403
    
    snapshot = ProctoringSnapshot(
        attempt_id=attempt_id,
        webcam_image=webcam_image,
        screen_image=screen_image
    )
    
    db.session.add(snapshot)
    db.session.commit()
    
    return jsonify({'success': True})

if __name__ == "__main__":
    with app.app_context():
        # TestAttempt.__table__.drop(db.engine)
    #     question1 = Question(
    #         test_id=1,
    #         title="Object-Oriented Programming",
    #         question_text="Can you explain the four fundamental principles of Object-Oriented Programming (OOP) and provide a brief example of how you've applied them in a past project?"
    #     )
        
    #     question2 = Question(
    #         test_id=1,
    #         title="Database Query Optimization",
    #         question_text="Describe a scenario where you had to optimize a slow-performing SQL query. What steps did you take to identify and resolve the issue?"
    #     )
        
    #     question3 = Question(
    #         test_id=1,
    #         title="Web Service Development",
    #         question_text="How would you design a RESTful API for a clinic management system? Outline the key endpoints and the data they would handle."
    #     )

    #     db.session.add(question1)
    #     db.session.add(question2)
    #     db.session.add(question3)
    #     db.session.commit()
        
        # first time starting point
        db.create_all()
        
    #     # Create a default teacher and student if none exist
        if not User.query.filter_by(role='admin').first():
            teacher = User(username='admin', role='admin')
            teacher.set_password('password')
            db.session.add(teacher)
        
    #     if not User.query.filter_by(role='student').first():
    #         student = User(username='student', role='student')
    #         student.set_password('password')
    #         db.session.add(student)

        db.session.commit()
    # app.config['SESSION_COOKIE_SECURE'] = True  # Only send cookie over HTTPS
    # app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'  # Allow cookies in most cases
    # app.config['SESSION_COOKIE_HTTPONLY'] = True  # Protect from JS access
    # app.run(host='0.0.0.0', port='5000',debug=True)
        app.run(host='0.0.0.0', port='443', ssl_context=('wildcard.nebulastree.internal.crt', 'wildcard.nebulastree.internal.key'))
