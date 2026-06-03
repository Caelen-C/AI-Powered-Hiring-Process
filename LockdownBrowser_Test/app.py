# app.py
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import os
import uuid
import datetime
import base64
from functools import wraps

app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24).hex()
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///proctored_test.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    role = db.Column(db.String(20), default='student')  # student or teacher
    tests = db.relationship('Test', backref='creator', lazy=True)
    attempts = db.relationship('TestAttempt', backref='student', lazy=True)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
        
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Test(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    duration_minutes = db.Column(db.Integer, default=60)
    creator_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    questions = db.relationship('Question', backref='test', lazy=True, cascade='all, delete-orphan')
    attempts = db.relationship('TestAttempt', backref='test', lazy=True)
    
class Question(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    test_id = db.Column(db.Integer, db.ForeignKey('test.id'), nullable=False)
    question_text = db.Column(db.Text, nullable=False)
    question_type = db.Column(db.String(20), default='multiple_choice')  # multiple_choice, text, etc.
    options = db.relationship('Option', backref='question', lazy=True, cascade='all, delete-orphan')
    
class Option(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    question_id = db.Column(db.Integer, db.ForeignKey('question.id'), nullable=False)
    option_text = db.Column(db.Text, nullable=False)
    is_correct = db.Column(db.Boolean, default=False)

class TestAttempt(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    test_id = db.Column(db.Integer, db.ForeignKey('test.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    start_time = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    end_time = db.Column(db.DateTime)
    is_completed = db.Column(db.Boolean, default=False)
    answers = db.relationship('Answer', backref='attempt', lazy=True, cascade='all, delete-orphan')
    proctoring_events = db.relationship('ProctoringEvent', backref='attempt', lazy=True, cascade='all, delete-orphan')
    
class Answer(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    attempt_id = db.Column(db.Integer, db.ForeignKey('test_attempt.id'), nullable=False)
    question_id = db.Column(db.Integer, db.ForeignKey('question.id'), nullable=False)
    selected_option_id = db.Column(db.Integer, db.ForeignKey('option.id'))
    text_answer = db.Column(db.Text)
    
class ProctoringEvent(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    attempt_id = db.Column(db.Integer, db.ForeignKey('test_attempt.id'), nullable=False)
    event_type = db.Column(db.String(50), nullable=False)  # tab_switch, fullscreen_exit, face_not_detected, etc.
    timestamp = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    details = db.Column(db.Text)
    screenshot = db.Column(db.Text)  # Base64 encoded image

class ProctoringSnapshot(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    attempt_id = db.Column(db.Integer, db.ForeignKey('test_attempt.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    webcam_image = db.Column(db.Text)  # Base64 encoded image
    screen_image = db.Column(db.Text)  # Base64 encoded image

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

# Routes
@app.route('/')
def index():
    if 'user_id' in session:
        user = User.query.get(session['user_id'])
        if user.role == 'teacher':
            tests = Test.query.filter_by(creator_id=user.id).all()
            return render_template('teacher_dashboard.html', tests=tests)
        else:
            tests = Test.query.all()
            return render_template('student_dashboard.html', tests=tests)
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            session['user_id'] = user.id
            return redirect(url_for('index'))
        
        return render_template('login.html', error='Invalid credentials')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        role = request.form.get('role', 'student')
        
        if User.query.filter_by(username=username).first():
            return render_template('register.html', error='Username already exists')
        
        user = User(username=username, role=role)
        user.set_password(password)
        
        db.session.add(user)
        db.session.commit()
        
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    return redirect(url_for('login'))

# Teacher routes
@app.route('/test/create', methods=['GET', 'POST'])
@teacher_required
def create_test():
    if request.method == 'POST':
        title = request.form.get('title')
        description = request.form.get('description')
        duration = int(request.form.get('duration', 60))
        
        test = Test(
            title=title,
            description=description,
            duration_minutes=duration,
            creator_id=session['user_id']
        )
        
        db.session.add(test)
        db.session.commit()
        
        return redirect(url_for('edit_test', test_id=test.id))
    return render_template('create_test.html')

@app.route('/test/<int:test_id>/edit', methods=['GET', 'POST'])
@teacher_required
def edit_test(test_id):
    test = Test.query.get_or_404(test_id)
    if test.creator_id != session['user_id']:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        test.title = request.form.get('title')
        test.description = request.form.get('description')
        test.duration_minutes = int(request.form.get('duration', 60))
        
        db.session.commit()
        return redirect(url_for('index'))
    
    return render_template('edit_test.html', test=test)

@app.route('/test/<int:test_id>/question/add', methods=['GET', 'POST'])
@teacher_required
def add_question(test_id):
    test = Test.query.get_or_404(test_id)
    if test.creator_id != session['user_id']:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        question_text = request.form.get('question_text')
        question_type = request.form.get('question_type')
        
        question = Question(
            test_id=test_id,
            question_text=question_text,
            question_type=question_type
        )
        
        db.session.add(question)
        db.session.commit()
        
        if question_type == 'multiple_choice':
            option_texts = request.form.getlist('option_text')
            correct_option = int(request.form.get('correct_option', 0))
            
            for i, opt_text in enumerate(option_texts):
                option = Option(
                    question_id=question.id,
                    option_text=opt_text,
                    is_correct=(i == correct_option)
                )
                db.session.add(option)
            
            db.session.commit()
        
        return redirect(url_for('edit_test', test_id=test_id))
    
    return render_template('add_question.html', test=test)

@app.route('/test/<int:test_id>/attempts')
@teacher_required
def view_test_attempts(test_id):
    test = Test.query.get_or_404(test_id)
    if test.creator_id != session['user_id']:
        return redirect(url_for('index'))
    
    attempts = TestAttempt.query.filter_by(test_id=test_id).all()
    return render_template('test_attempts.html', test=test, attempts=attempts)

@app.route('/attempt/<int:attempt_id>/review')
@teacher_required
def review_attempt(attempt_id):
    attempt = TestAttempt.query.get_or_404(attempt_id)
    test = attempt.test
    
    if test.creator_id != session['user_id']:
        return redirect(url_for('index'))
    
    events = ProctoringEvent.query.filter_by(attempt_id=attempt_id).order_by(ProctoringEvent.timestamp).all()
    snapshots = ProctoringSnapshot.query.filter_by(attempt_id=attempt_id).order_by(ProctoringSnapshot.timestamp).all()
    
    return render_template('review_attempt.html', attempt=attempt, events=events, snapshots=snapshots)

# Student routes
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
        start_time=datetime.datetime.now(datetime.timezone.utc)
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
    elapsed_seconds = (datetime.datetime.utcnow() - attempt.start_time).total_seconds()
    total_seconds = attempt.test.duration_minutes * 60
    remaining_seconds = max(0, total_seconds - elapsed_seconds)
    
    if remaining_seconds <= 0:
        # Time's up, automatically submit the test
        attempt.is_completed = True
        attempt.end_time = datetime.datetime.utcnow()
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
    attempt.end_time = datetime.datetime.utcnow()
    
    db.session.commit()
    return redirect(url_for('index'))

# Proctoring API endpoints
@app.route('/api/proctoring/event', methods=['POST'])
@login_required
def log_proctoring_event():
    data = request.json
    attempt_id = data.get('attempt_id')
    event_type = data.get('event_type')
    details = data.get('details', '')
    screenshot = data.get('screenshot', '')
    
    attempt = TestAttempt.query.get_or_404(attempt_id)
    if attempt.user_id != session['user_id']:
        return jsonify({'error': 'Unauthorized'}), 403
    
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
@login_required
def save_proctoring_snapshot():
    data = request.json
    attempt_id = data.get('attempt_id')
    webcam_image = data.get('webcam_image', '')
    screen_image = data.get('screen_image', '')
    
    attempt = TestAttempt.query.get_or_404(attempt_id)
    if attempt.user_id != session['user_id']:
        return jsonify({'error': 'Unauthorized'}), 403
    
    snapshot = ProctoringSnapshot(
        attempt_id=attempt_id,
        webcam_image=webcam_image,
        screen_image=screen_image
    )
    
    db.session.add(snapshot)
    db.session.commit()
    
    return jsonify({'success': True})

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        
        # Create a default teacher and student if none exist
        if not User.query.filter_by(role='teacher').first():
            teacher = User(username='teacher', role='teacher')
            teacher.set_password('password')
            db.session.add(teacher)
        
        if not User.query.filter_by(role='student').first():
            student = User(username='student', role='student')
            student.set_password('password')
            db.session.add(student)
        
        db.session.commit()
    
    app.run(debug=True)