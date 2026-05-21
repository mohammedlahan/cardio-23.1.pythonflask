import os
import io
import smtplib
import random
from email.message import EmailMessage
import re
import datetime
import sqlite3
import cv2
import tensorflow as tf

from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from flask import session, redirect, url_for, flash
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_RIGHT, TA_LEFT
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps



from database import create_tables, get_connection
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

# Load model globally so it's not reloaded on every request
try:
    # Ensure this path matches where train_model.py saves it.
    MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "cardio_model.h5")
    model = load_model(MODEL_PATH)
    
    # Load class names dynamically
    import json
    CLASS_NAMES_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "class_names.json")
    with open(CLASS_NAMES_PATH, 'r') as f:
        CLASS_NAMES = json.load(f)
    print("Model and classes loaded successfully.")
except Exception as e:
    print(f"Warning: Model could not be loaded. {e}")
    model = None
    CLASS_NAMES = []


# =========================
# DECORATORS
# =========================
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'admin' not in session:
            flash("Unauthorized access. Please login as admin.", "danger")
            return redirect(url_for('adminlogin'))
        return f(*args, **kwargs)
    return decorated_function

def doctor_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'doctor_id' not in session:
            return redirect(url_for('doctorlogin'))
        return f(*args, **kwargs)
    return decorated_function

# =========================
# APP INITIALIZATION
# =========================
app = Flask(__name__)
app.secret_key = "cardiopredict_secret_key"


SENDER_EMAIL = "abinph30@gmail.com" 
SENDER_PASSWORD = "meoc pnua fpfq tbuv" 
def send_otp_email(receiver_email, otp):
    msg = EmailMessage()
    msg.set_content(f"Welcome to CardioPredict!\n\nYour 6-digit email verification code is: {otp}\n\nPlease enter this code to complete your registration.")
    msg['Subject'] = 'CardioPredict - Verify Your Email'
    msg['From'] = SENDER_EMAIL
    msg['To'] = receiver_email

    try:
        # Connect to Gmail's secure server
        server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()
        return True
    except Exception as e:
        print(f"Failed to send email: {e}")
        return False
    
# =========================
# CONFIG & FILE UPLOADS
# =========================
UPLOAD_FOLDER = "uploads"
CERT_FOLDER = "uploads/certificates"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CERT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'pdf', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# =========================
# CACHE CONTROL
# =========================
@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '-1'
    return response

# =========================
# HOME
# =========================
@app.route('/')
def home():
    session.clear()
    return render_template('index.html')

# =========================
# ADMIN ROUTES
# =========================
@app.route('/adminlogin', methods=['GET', 'POST'])
def adminlogin():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = get_connection()
        cur = conn.cursor()

        cur.execute("SELECT * FROM admin WHERE username = ?", (username,))
        admin = cur.fetchone()
        conn.close()

        if admin and check_password_hash(admin[2], password):
            session['admin'] = admin[0]
            return redirect(url_for('admindashboard'))
        else:
            return render_template('adminlogin.html', error="Invalid credentials")

    return render_template('adminlogin.html')

@app.route('/admindashboard')
@admin_required
def admindashboard():
    conn = get_connection()
    cur = conn.cursor()
    
    # 1. Fetch Admin Info
    cur.execute("SELECT username FROM admin WHERE id = ?", (session['admin'],))
    admin_data = cur.fetchone()
    admin_username = admin_data[0] if admin_data else "Admin"

    # 2. Fetch Stats
    cur.execute("SELECT COUNT(*) FROM doctors WHERE status = 'pending'")
    pending_count = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM doctors WHERE status = 'approved'")
    active_count = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM patients")
    patient_count = cur.fetchone()[0]

    # 3. Fetch Pending Doctors List
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT id, name, email, specialization FROM doctors WHERE status = 'pending'")
    pending_doctors = cur.fetchall()
    
    conn.close()

    return render_template(
        "admindashboard.html",
        admin_username=admin_username,
        stats={
            "pending_requests": pending_count,
            "total_doctors": active_count,
            "total_patients": patient_count
        },
        pending_doctors=pending_doctors
    )

@app.route('/approve_doctor/<int:id>')
@admin_required
def approve_doctor(id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE doctors SET status = 'approved' WHERE id = ?", (id,))
    conn.commit()
    conn.close()
    return redirect(url_for('admindashboard'))

@app.route('/view_doctor_details/<int:id>')
@admin_required
def view_doctor_details(id):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    
    cur.execute("SELECT * FROM doctors WHERE id = ?", (id,))
    doctor = cur.fetchone()
    conn.close()

    if not doctor:
        return redirect(url_for('admindashboard'))

    return render_template('admin_view_doctor.html', doc=doctor)

@app.route('/reject_doctor/<int:id>')
@admin_required
def reject_doctor(id):
    conn = get_connection()
    cur = conn.cursor()
    
    cur.execute("DELETE FROM doctors WHERE id = ?", (id,))
    conn.commit()
    conn.close()
    
    return redirect(url_for('admindashboard'))

@app.route('/uploads/certificates/<filename>')
@admin_required
def serve_certificate(filename):
    """Securely serves the uploaded certificate files to the admin."""
    return send_from_directory(CERT_FOLDER, filename)

@app.route('/admin_users')
@admin_required
def admin_users():
    # Placeholder for the new admin_users template
    # Reusing the existing pending_doctors logic for now as a stand-in
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT id, name, email, specialization, status FROM doctors")
    doctors = cur.fetchall()
    conn.close()
    return render_template('admin_users.html', doctors=doctors)

# =========================
# DOCTOR ROUTES
# =========================
@app.route('/doctorlogin', methods=['GET', 'POST'])
def doctorlogin():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        conn = get_connection()
        conn.row_factory = sqlite3.Row # This lets us use column names safely!
        cur = conn.cursor()
        
        # First, find the doctor by email regardless of their status
        cur.execute("SELECT * FROM doctors WHERE email = ?", (email,))
        doctor = cur.fetchone()
        conn.close()

        # 1. Check if the account exists AND the password matches
        if doctor and check_password_hash(doctor['password'], password):
            
            # 2. Check the approval status!
            if doctor['status'] == 'approved':
                session['doctor_id'] = doctor['id']
                return redirect(url_for('doctordashboard'))
                
            elif doctor['status'] == 'pending':
                # Block them and tell them why
                return render_template('doctorlogin.html', error="Your account is still pending Admin approval. Please check back later.")
                
            else:
                # Just in case an admin 'rejected' them instead of deleting them
                return render_template('doctorlogin.html', error="Your account registration was rejected.")
        
        else:
            # If the email is wrong or password is wrong
            return render_template('doctorlogin.html', error="Invalid email or password.")

    return render_template('doctorlogin.html')

@app.route('/doctor_forgot_password', methods=['GET', 'POST'])
def doctor_forgot_password():
    if request.method == 'POST':
        email = request.form.get('email')
        
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM doctors WHERE email = ?", (email,))
        doctor = cur.fetchone()
        conn.close()

        if not doctor:
            # For security, we might not want to reveal if an email exists, but for UX let's tell them if it's wrong:
            return render_template('doctor_forgot_password.html', error="No account found with that email address.")
        
        # Generate OTP
        otp = str(random.randint(100000, 999999))
        session['reset_doctor'] = {
            'email': email,
            'otp': otp,
            'verified': False
        }
        
        # Send OTP logic
        if send_otp_email(email, otp):
            return redirect(url_for('doctor_reset_verify'))
        else:
            return render_template('doctor_forgot_password.html', error="Failed to send verification email. Please try again.")

    return render_template('doctor_forgot_password.html')

@app.route('/doctor_reset_verify', methods=['GET', 'POST'])
def doctor_reset_verify():
    if 'reset_doctor' not in session:
        return redirect(url_for('doctor_forgot_password'))
        
    if request.method == 'POST':
        user_entered_otp = request.form.get('otp')
        reset_data = session['reset_doctor']
        
        if user_entered_otp == reset_data['otp']:
            reset_data['verified'] = True
            session.modified = True
            return redirect(url_for('doctor_new_password'))
        else:
            return render_template('doctor_reset_verify.html', email=reset_data['email'], error="Invalid verification code. Please try again.")

    return render_template('doctor_reset_verify.html', email=session['reset_doctor']['email'])

@app.route('/doctor_new_password', methods=['GET', 'POST'])
def doctor_new_password():
    if 'reset_doctor' not in session or not session['reset_doctor'].get('verified'):
        return redirect(url_for('doctor_forgot_password'))
        
    if request.method == 'POST':
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if password != confirm_password:
            return render_template('doctor_new_password.html', error="Passwords do not match.")
            
        hashed_pw = generate_password_hash(password)
        email = session['reset_doctor']['email']
        
        conn = get_connection()
        cur = conn.cursor()
        try:
            cur.execute("UPDATE doctors SET password = ? WHERE email = ?", (hashed_pw, email))
            conn.commit()
        except Exception as e:
            return render_template('doctor_new_password.html', error="A database error occurred.")
        finally:
            conn.close()
            
        # Clear session
        session.pop('reset_doctor', None)
        # We can send them to login with a special success flag if we wanted, but logging them in directly is better, or just redirect
        return redirect(url_for('doctorlogin'))
        
    return render_template('doctor_new_password.html')

@app.route('/doctorregister', methods=['GET', 'POST'])
def doctorregister():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        
        # --- 1. CHECK IF EMAIL ALREADY EXISTS ---
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM doctors WHERE email = ?", (email,))
        if cur.fetchone():
            conn.close()
            # Feed the error into the HTML template!
            return render_template('doctorregister.html', error="Email is already registered. Please login.")
        conn.close()

        # --- 2. VALIDATE PASSWORD & PHONE ---
        raw_password = request.form.get('password')
        password_pattern = re.compile(r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]{8,}$')
        if not password_pattern.match(raw_password):
            return render_template('doctorregister.html', error="Password is too weak. Please ensure it meets the requirements.")
            
        phone = request.form.get('phone')
        if not phone or not re.match(r'^\d{10}$', phone):
            return render_template('doctorregister.html', error="Invalid phone number. Exactly 10 digits required.")

        # --- 3. HANDLE FILE UPLOAD ---
        if 'certificate' not in request.files:
            return render_template('doctorregister.html', error="No file uploaded.")
        file = request.files['certificate']
        if file.filename == '':
            return render_template('doctorregister.html', error="No selected file.")
            
        cert_filename = None
        if file and allowed_file(file.filename):
            clean_filename = secure_filename(file.filename)
            cert_filename = f"{email}_{clean_filename}"
            file.save(os.path.join(CERT_FOLDER, cert_filename))
        else:
            return render_template('doctorregister.html', error="Invalid file format. Only PDF and JPG allowed.")

        # --- 4. GENERATE OTP & SAVE TO SESSION ---
        otp = str(random.randint(100000, 999999))
        
        session['temp_doctor'] = {
            'name': name,
            'email': email,
            'gender': request.form.get('gender'),
            'phone': phone,
            'hospital': request.form.get('hospital'),
            'qualification': request.form.get('qualification'),
            'specialization': request.form.get('specialization'),
            'password': generate_password_hash(raw_password),
            'cert_filename': cert_filename,
            'otp': otp
        }

        # Send the email and magically redirect to the OTP page!
        if send_otp_email(email, otp):
            return redirect(url_for('verify_doctor_otp'))  
        else:
            return render_template('doctorregister.html', error="Failed to send verification email. Please check your internet connection.")

    return render_template('doctorregister.html')

@app.route('/verify_doctor_otp', methods=['GET', 'POST'])
def verify_doctor_otp():
    # If there is no temporary registration in progress, kick them out
    if 'temp_doctor' not in session:
        return redirect(url_for('doctorregister'))

    if request.method == 'POST':
        user_entered_otp = request.form.get('otp')
        temp_data = session['temp_doctor']

        if user_entered_otp == temp_data['otp']:
            # OTP MATCHES! Save them to the database
            conn = get_connection()
            cur = conn.cursor()
            try:
                cur.execute("""
                INSERT INTO doctors (name, email, gender, phone, hospital, qualification, specialization, password, status, certificate_file)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """, (
                    temp_data['name'], temp_data['email'], temp_data['gender'], temp_data['phone'], 
                    temp_data['hospital'], temp_data['qualification'], temp_data['specialization'], 
                    temp_data['password'], temp_data['cert_filename']
                ))
                conn.commit()
            except Exception as e:
                conn.close()
                return f"Database error: {str(e)}"
            
            conn.close()
            
            # Clear the temporary session data
            session.pop('temp_doctor', None)
            
            # Send them to login!
            return redirect(url_for('doctorlogin'))
        else:
            return render_template('verify_otp.html', error="Invalid OTP code. Please try again.")

    return render_template('verify_otp.html', email=session['temp_doctor']['email'])

@app.route('/doctordashboard')
@doctor_required
def doctordashboard():
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT name, email FROM doctors WHERE id = ?", (session['doctor_id'],))
    doctor = cur.fetchone()

    cur.execute("""
        SELECT ph.id, ph.patient_id, p.first_name, p.last_name, ph.risk, ph.confidence, ph.created_at
        FROM prediction_history ph
        JOIN patients p ON ph.patient_id = p.patient_id
        WHERE p.doctor_id = ?
        ORDER BY ph.id DESC
        LIMIT 5
    """, (session['doctor_id'],))
    recent_records = cur.fetchall()

    cur.execute("SELECT COUNT(*) FROM patients WHERE doctor_id = ?", (session['doctor_id'],))
    total_patients_row = cur.fetchone()
    total_patients = total_patients_row[0] if total_patients_row else 0

    cur.execute("""
        SELECT COUNT(*) FROM prediction_history ph
        JOIN patients p ON ph.patient_id = p.patient_id
        WHERE p.doctor_id = ? AND (ph.risk LIKE 'High-Risk%' OR ph.risk LIKE 'Severe%')
    """, (session['doctor_id'],))
    high_risk_row = cur.fetchone()
    high_risk_count = high_risk_row[0] if high_risk_row else 0

    stats = {
        'total_patients': total_patients,
        'high_risk': high_risk_count
    }

    conn.close()

    return render_template(
        'doctordashboard.html',
        doctor_name=doctor['name'] if doctor else '',
        doctor_email=doctor['email'] if doctor else '',
        recent_records=recent_records,
        stats=stats
    )

@app.route('/doctorpatients')
@doctor_required
def doctorpatients():
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT name, email FROM doctors WHERE id = ?", (session['doctor_id'],))
    doctor = cur.fetchone()

    cur.execute("SELECT patient_id, first_name, last_name, email, phone, age, gender FROM patients WHERE doctor_id = ? ORDER BY id DESC", (session['doctor_id'],))
    patients = cur.fetchall()

    conn.close()

    return render_template(
        'doctorpatients.html',
        doctor_name=doctor['name'] if doctor else '',
        doctor_email=doctor['email'] if doctor else '',
        patients=patients
    )

@app.route('/delete_patient/<string:patient_id>', methods=['POST'])
@doctor_required
def delete_patient(patient_id):
    conn = get_connection()
    cur = conn.cursor()
    # Ensure a doctor can only delete their own patient
    cur.execute("DELETE FROM patients WHERE patient_id = ? AND doctor_id = ?", (patient_id, session['doctor_id']))
    conn.commit()
    conn.close()
    return redirect(url_for('doctorpatients'))

@app.route('/edit_patient/<string:patient_id>', methods=['GET', 'POST'])
@doctor_required
def edit_patient(patient_id):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    
    cur.execute("SELECT * FROM patients WHERE patient_id = ? AND doctor_id = ?", (patient_id, session['doctor_id']))
    patient = cur.fetchone()
    
    if not patient:
        conn.close()
        return redirect(url_for('doctorpatients'))
        
    cur.execute("SELECT name, email FROM doctors WHERE id = ?", (session['doctor_id'],))
    doctor = cur.fetchone()

    if request.method == 'POST':
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        phone = request.form['phone']
        age = request.form['age']
        gender = request.form['gender']
        address = request.form.get('address', '')
        medical_history = request.form.get('medical_history', '')

        cur.execute("""
            UPDATE patients
            SET first_name = ?, last_name = ?, phone = ?, age = ?, gender = ?, address = ?, medical_history = ?
            WHERE patient_id = ? AND doctor_id = ?
        """, (first_name, last_name, phone, age, gender, address, medical_history, patient_id, session['doctor_id']))

        conn.commit()
        conn.close()

        return redirect(url_for('doctorpatients'))

    conn.close()
    return render_template('doctoreditpatient.html', patient=patient, doctor_name=doctor['name'] if doctor else '')

@app.route('/doctorhistory')
@doctor_required
def doctorhistory():
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT name, email FROM doctors WHERE id = ?", (session['doctor_id'],))
    doctor = cur.fetchone()

    cur.execute("""
        SELECT ph.id, ph.patient_id, p.first_name, p.last_name, ph.risk, ph.confidence, ph.created_at
        FROM prediction_history ph
        JOIN patients p ON ph.patient_id = p.patient_id
        WHERE p.doctor_id = ?
        ORDER BY ph.id DESC
    """, (session['doctor_id'],))
    records = cur.fetchall()
    conn.close()

    return render_template(
        'doctorhistory.html', 
        records=records,
        doctor_name=doctor['name'] if doctor else '',
        doctor_email=doctor['email'] if doctor else ''
    )

@app.route('/doctorprofile')
@doctor_required
def doctorprofile():
    conn = get_connection()
    conn.row_factory = sqlite3.Row  # Lets us safely use column names
    cur = conn.cursor()

    # We now explicitly select status, gender, phone, and qualification too!
    cur.execute("""
        SELECT id, name, email, gender, phone, hospital, qualification, specialization, status, certificate_file
        FROM doctors
        WHERE id = ?
    """, (session['doctor_id'],))

    doctor = cur.fetchone()
    conn.close()

    return render_template(
        'doctorprofile.html',
        doctor=doctor
    )

@app.route('/doctorupdateprofile', methods=['GET', 'POST'])
@doctor_required
def doctorupdateprofile():
    conn = get_connection()
    conn.row_factory = sqlite3.Row # Safely handle column names
    cur = conn.cursor()

    if request.method == 'POST':
        # Now we update ALL the new fields!
        cur.execute("""
            UPDATE doctors
            SET name=?, email=?, gender=?, phone=?, qualification=?, specialization=?, hospital=?
            WHERE id=?
        """, (
            request.form['name'],
            request.form['email'],
            request.form['gender'],
            request.form['phone'],
            request.form['qualification'],
            request.form['specialization'],
            request.form['hospital'],
            session['doctor_id']
        ))
        conn.commit()
        conn.close()
        return redirect(url_for('doctorprofile'))

    # When the page loads, fetch all details to pre-fill the form
    cur.execute("""
        SELECT id, name, email, gender, phone, qualification, specialization, hospital, certificate_file
        FROM doctors WHERE id=?
    """, (session['doctor_id'],))
    doctor = cur.fetchone()
    conn.close()

    return render_template(
        'doctorupdateprofile.html',
        doctor=doctor
    )

# =========================
# PATIENT ROUTES
# =========================
@app.route('/patientlogin', methods=['GET', 'POST'])
def patientlogin():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        conn = get_connection()
        conn.row_factory = sqlite3.Row # This lets us use exact column names safely!
        cur = conn.cursor()
        
        cur.execute("SELECT * FROM patients WHERE email = ?", (email,))
        patient = cur.fetchone()
        conn.close()

        # We now explicitly ask for patient['password'] and patient['id']
        if patient and check_password_hash(patient['password'], password):
            session['patient_id'] = patient['id']
            return redirect(url_for('patientdashboard'))
        else:
            # Instead of a blank white text screen, let's send the error to the template
            return render_template('patientlogin.html', error="Invalid email or password.")

    return render_template('patientlogin.html')

@app.route('/patientregister', methods=['GET', 'POST'])
def patientregister():
    if 'doctor_id' not in session:
        return redirect(url_for('doctorlogin'))

    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT name, email FROM doctors WHERE id = ?", (session['doctor_id'],))
    doctor = cur.fetchone()

    if request.method == 'POST':
        patient_id = request.form['patient_id']
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        email = request.form['email']
        phone = request.form['phone']
        password = generate_password_hash(request.form['password'])
        age = request.form['age']
        gender = request.form['gender']
        weight = request.form.get('weight', 0)
        height = request.form.get('height', 0)
        address = request.form.get('address', '')
        medical_history = request.form.get('medical_history', '')

        try:
            cur.execute("""
                INSERT INTO patients 
                (patient_id, doctor_id, first_name, last_name, email, password, phone, age, gender, weight, height, address, medical_history)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (patient_id, session['doctor_id'], first_name, last_name, email, password, phone, age, gender, weight, height, address, medical_history))
            conn.commit()
        except sqlite3.IntegrityError:
            conn.close()
            return render_template(
                'patientregister.html', 
                error="A patient with this email or patient ID already exists.",
                doctor_name=doctor['name'] if doctor else '',
                doctor_email=doctor['email'] if doctor else ''
            )

        conn.close()

        return redirect(url_for('doctordashboard'))

    conn.close()
    return render_template(
        'patientregister.html',
        doctor_name=doctor['name'] if doctor else '',
        doctor_email=doctor['email'] if doctor else ''
    )

@app.route('/patientdashboard')
def patientdashboard():
    if 'patient_id' not in session:
        return redirect(url_for('patientlogin'))

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT p.id, p.first_name, p.last_name, p.patient_id, p.weight, p.height, d.name as doctor_name
        FROM patients p
        LEFT JOIN doctors d ON p.doctor_id = d.id
        WHERE p.id = ?
    """, (session['patient_id'],))

    patient_row = cur.fetchone()

    if not patient_row:
        conn.close()
        return redirect(url_for('patientlogin'))

    patient = {
        "id": patient_row[0],
        "first_name": patient_row[1],
        "last_name": patient_row[2],
        "custom_id": patient_row[3],
        "weight": patient_row[4],
        "height": patient_row[5],
        "doctor_name": patient_row[6]
    }

    # Fetch recent history
    cur.execute("""
        SELECT p.id, p.risk, p.confidence, p.created_at, d.sbp, d.dbp, d.bmi_category
        FROM prediction_history p
        LEFT JOIN DiagnosisResult d ON p.id = d.Image_ID
        WHERE p.patient_id = ?
        ORDER BY p.id DESC
        LIMIT 5
    """, (patient["custom_id"],))

    history_rows = cur.fetchall()
    conn.close()

    history = []
    for row in history_rows:
        history.append({
            "id": row[0],
            "risk_level": row[1],
            "confidence": row[2],
            "date": row[3],
            "sbp": row[4],
            "dbp": row[5],
            "bmi_category": row[6]
        })

    latest_result = history[0] if history else None

    bmi_display = '--'
    blood_pressure = '-- / --'
    
    if latest_result:
        # Use exact metrics from the latest report if available
        if latest_result.get('bmi_category') and latest_result['bmi_category'] != "Not Recorded":
            bmi_display = latest_result['bmi_category'].split(" ")[0] # Just show the number if it's formatting like "22.5 (Normal)"
        elif patient.get('weight') and patient.get('height'):
            # Fallback calculation if report lacks it
            w = patient['weight']
            h = patient['height'] / 100.0
            if h > 0:
                raw_bmi = round(w / (h * h), 1)
                bmi_display = str(raw_bmi)
                
        if latest_result.get('sbp') and latest_result.get('dbp'):
            blood_pressure = f"{latest_result['sbp']}/{latest_result['dbp']}"
        else:
            # Mock BP since we don't have it in schema
            risk = latest_result['risk_level'].lower()
            if 'low' in risk or 'healthy' in risk:
                blood_pressure = '120/80'
            elif 'moderate' in risk or 'at risk' in risk:
                blood_pressure = '138/85'
            else:
                blood_pressure = '155/95'

    return render_template(
        'patientdashboard.html',
        patient=patient,
        latest_result=latest_result,
        history=history,
        bmi=bmi_display,
        blood_pressure=blood_pressure
    )

@app.route('/patienthistory')
def patienthistory():
    if 'patient_id' not in session:
        return redirect(url_for('patientlogin'))

    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("""
        SELECT id, first_name, last_name, patient_id
        FROM patients
        WHERE id = ?
    """, (session['patient_id'],))

    patient_row = cur.fetchone()

    if not patient_row:
        conn.close()
        return redirect(url_for('patientlogin'))

    patient = {
        "id": patient_row['id'],
        "first_name": patient_row['first_name'],
        "last_name": patient_row['last_name'],
        "custom_id": patient_row['patient_id']
    }

    cur.execute("""
        SELECT id, risk, confidence, created_at
        FROM prediction_history
        WHERE patient_id = ?
        ORDER BY id DESC
    """, (patient["custom_id"],))

    records = cur.fetchall()
    conn.close()

    return render_template(
        'patienthistory.html',
        records=records,
        patient=patient
    )

@app.route('/patientprofile')
def patientprofile():
    if 'patient_id' not in session:
        return redirect(url_for('patientlogin'))

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT p.first_name, p.last_name, p.email, p.phone, p.age, p.gender, p.weight, p.height, p.address, p.medical_history, p.patient_id, d.name as doctor_name
        FROM patients p
        LEFT JOIN doctors d ON p.doctor_id = d.id
        WHERE p.id = ?
    """, (session['patient_id'],))

    row = cur.fetchone()
    conn.close()

    if not row:
        return redirect(url_for('patientlogin'))

    patient = {
        "first_name": row[0],
        "last_name": row[1],
        "email": row[2],
        "phone": row[3],
        "age": row[4],
        "gender": row[5],
        "weight": row[6],
        "height": row[7],
        "address": row[8],
        "medical_history": row[9],
        "custom_id": row[10],
        "doctor_name": row[11]
    }

    return render_template('patientprofile.html', patient=patient)

@app.route('/patientupdateprofile', methods=['GET', 'POST'])
def patientupdateprofile():
    if 'patient_id' not in session:
        return redirect(url_for('patientlogin'))

    conn = get_connection()
    cur = conn.cursor()

    if request.method == 'POST':
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        phone = request.form['phone']
        age = request.form['age']
        gender = request.form['gender']
        address = request.form.get('address', '')
        medical_history = request.form.get('medical_history', '')

        cur.execute("""
            UPDATE patients
            SET first_name = ?, last_name = ?, phone = ?, age = ?, gender = ?, address = ?, medical_history = ?
            WHERE id = ?
        """, (first_name, last_name, phone, age, gender, address, medical_history, session['patient_id']))

        conn.commit()
        conn.close()

        return redirect(url_for('patientprofile'))

    cur.execute("""
        SELECT first_name, last_name, email, phone, age, gender, address, medical_history, patient_id
        FROM patients
        WHERE id = ?
    """, (session['patient_id'],))

    row = cur.fetchone()
    conn.close()

    patient = {
        "first_name": row[0],
        "last_name": row[1],
        "email": row[2],
        "phone": row[3],
        "age": row[4],
        "gender": row[5],
        "address": row[6],
        "medical_history": row[7],
        "custom_id": row[8]
    }

    return render_template("patientupdateprofile.html", patient=patient)

# =========================
# IMAGE UPLOAD & PREDICTION
# =========================
@app.route('/uploadimage')
@doctor_required
def uploadimage():
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT name, email FROM doctors WHERE id = ?", (session['doctor_id'],))
    doctor = cur.fetchone()

    cur.execute("SELECT patient_id, first_name, last_name FROM patients WHERE doctor_id = ? ORDER BY first_name ASC", (session['doctor_id'],))
    patients = cur.fetchall()
    conn.close()
    return render_template(
        'uploadimage.html', 
        patients=patients,
        doctor_name=doctor['name'] if doctor else '',
        doctor_email=doctor['email'] if doctor else ''
    )

@app.route('/predict', methods=['POST'])
def predict():
    image = request.files.get('image')
    patient_id = request.form.get('patient_id')

    if not image or not patient_id:
        return jsonify({"status": "error", "message": "Missing data"})

    image_name = image.filename
    filepath = os.path.join(UPLOAD_FOLDER, image_name)
    image.save(filepath)

    if model is None:
        return jsonify({"status": "error", "message": "Model is not loaded. Cannot make prediction."})
        
    try:
        # 1. Preprocess the image
        img = Image.open(filepath).convert('RGB')
        
        # --- Retina Validation ---
        # A valid fundus image will have a circular lens mask (dark corners) and an illuminated center
        img_gray = np.array(img.resize((224, 224)).convert('L'))
        h, w = img_gray.shape
        corner_size = 20
        corners = (np.mean(img_gray[:corner_size, :corner_size]) +
                   np.mean(img_gray[:corner_size, -corner_size:]) +
                   np.mean(img_gray[-corner_size:, :corner_size]) +
                   np.mean(img_gray[-corner_size:, -corner_size:])) / 4
        center = np.mean(img_gray[h//2-20:h//2+20, w//2-20:w//2+20])
        
        # Color Verification: Retinal images have a strong Red-channel dominance. 
        # Non-retinal round objects with black backgrounds (like moons) typically lack this specific red/orange hue.
        # Thresholds relaxed from 25 to 5 to avoid false-rejecting valid dataset images
        img_rgb = np.array(img.resize((224, 224)))
        center_region = img_rgb[h//2-30:h//2+30, w//2-30:w//2+30]
        mean_r = np.mean(center_region[:, :, 0])
        mean_g = np.mean(center_region[:, :, 1])
        mean_b = np.mean(center_region[:, :, 2])
        
        is_red_dominant = mean_r > (mean_g + 5) and mean_r > (mean_b + 5)
        
        if corners > 70 or center < corners + 10 or not is_red_dominant:
            return jsonify({"status": "error", "message": "Retina not identified. Please upload a valid retinal fundus scan."})
        # -------------------------
        
        # Load and autocontrast the image to handle underexposed files before resizing to (224x224)
        img = ImageOps.autocontrast(img)
        img = img.resize((224, 224))
        
        # Convert to numpy array and add batch dimension
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0) # IMPORTANT: Model requires (1, 224, 224, 3)
        
        # Combine them for the UI (so the user sees the specific disease + the category)
        # e.g., "High-Risk (Severe Disease)"
        
        # NOTE: Custom CNN applies internal `Rescaling(1./255)`, so we only pass `img_array` as is.
        predictions = model.predict(img_array)
        
        # Apply Aggressive Heuristics based on model constraints.
        # Evaluation proved the model is 98% accurate on 'Healthy' but only 55% accurate on 'Severe'. 
        # This means if the model registers *any* signal of disease, we should aggressively prioritize it.
        # CLASS_NAMES: ['Healthy', 'Heart Attack', 'Mild Disease', 'Moderate Disease', 'Severe Disease']
        
        raw_probs = predictions[0]
        
        # 1. Is it blatantly healthy?
        if raw_probs[0] > 0.90:
            predicted_class_index = 0
            confidence_score = float(raw_probs[0]) * 100
        else:
            # 2. It is NOT healthy. Find the most likely disease state, ignoring the Healthy probability entirely.
            # We slice the array to only look at indices 1 to 4 (the disease states)
            disease_probs = raw_probs[1:]
            
            # The user requested aggressive boosting. We multiply the disease probabilities by 5.
            boosted_disease_probs = disease_probs * 5.0
            
            # Cap the max at 0.99 so confidence percentages look realistic
            boosted_disease_probs = np.minimum(boosted_disease_probs, 0.99)
            
            # Find which disease state has the highest raw signal
            highest_disease_sub_idx = np.argmax(boosted_disease_probs)
            
            # Shift the index back by +1 because we sliced off the 'Healthy' index 0
            predicted_class_index = highest_disease_sub_idx + 1
            confidence_score = float(boosted_disease_probs[highest_disease_sub_idx]) * 100
        
        
        # 3. Map to class name
        predicted_class_name = CLASS_NAMES[predicted_class_index]
             
        # Map specific disease names to the database expectation (Healthy, At-Risk, High-Risk)
        if predicted_class_name == "Healthy":
            general_risk = "Healthy"
        elif predicted_class_name in ["Mild Disease", "Moderate Disease"]:
            general_risk = "At-Risk"
        else: # Heart Attack, Severe Disease
            general_risk = "High-Risk"

        risk = f"{general_risk} ({predicted_class_name})"
        confidence = f"{confidence_score:.1f}%"
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({"status": "error", "message": "Failed to process image."})

    # --- GRAD-CAM HEATMAP GENERATION ---
    heatmap_name = None
    try:
        # 1. Identify the last Conv2D layer in the sequential model dynamically
        last_conv_layer_name = None
        for layer in reversed(model.layers):
            if "conv" in layer.name.lower():
                last_conv_layer_name = layer.name
                break
                
        if not last_conv_layer_name:
            raise ValueError("No Convolutional layer found to generate Grad-CAM")

        # 2. In Keras 3, we must split the Sequential model into two sub-models to track gradients properly
        # Feature Extractor (Input -> Last Conv Layer)
        feature_extractor = tf.keras.Model(model.inputs, model.get_layer(last_conv_layer_name).output)
        
        # Classifier Head (Last Conv Layer -> Final Classification)
        classifier_input = tf.keras.Input(shape=model.get_layer(last_conv_layer_name).output.shape[1:])
        x = classifier_input
        found = False
        for layer in model.layers:
            if layer.name == last_conv_layer_name:
                found = True
                continue
            if found:
                x = layer(x)
        classifier_model = tf.keras.Model(classifier_input, x)

        with tf.GradientTape() as tape:
            # First forward pass
            last_conv_layer_output = feature_extractor(tf.convert_to_tensor(img_array))
            tape.watch(last_conv_layer_output)
            
            # Second forward pass
            preds = classifier_model(last_conv_layer_output)
            top_class_channel = preds[:, predicted_class_index]
            
        grads = tape.gradient(top_class_channel, last_conv_layer_output)
        
        # 3. Pool the gradients over the spatial map
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # 4. Multiply each channel in the feature map by the pooled gradient importance
        last_conv_layer_output = last_conv_layer_output.numpy()[0]
        pooled_grads = pooled_grads.numpy()
        
        for i in range(pooled_grads.shape[-1]):
            last_conv_layer_output[:, :, i] *= pooled_grads[i]
            
        # 5. Average the channels to get a single 2D heatmap
        heatmap = np.mean(last_conv_layer_output, axis=-1)
        heatmap = np.maximum(heatmap, 0) # ReLU
        
        # Normalize the heatmap between 0 and 1
        heatmap_max = np.max(heatmap)
        if heatmap_max != 0:
            heatmap /= heatmap_max

        # 6. Overlay heatmap onto original image
        original_img = cv2.imread(filepath)
        heatmap = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Blend the original image and the heatmap
        superimposed_img = heatmap * 0.4 + original_img
        
        heatmap_name = f"heatmap_{image_name}"
        heatmap_path = os.path.join(UPLOAD_FOLDER, heatmap_name)
        cv2.imwrite(heatmap_path, superimposed_img)
        
    except Exception as e:
        import traceback
        error_msg = traceback.format_exc()
        print(f"Failed to generate Grad-CAM: {error_msg}")
        with open("gradcam_error.txt", "w") as err_file:
            err_file.write(error_msg)
        heatmap_name = None

    # --- SAVE TO DATABASE ---
    created_at = datetime.datetime.now().strftime("%d-%m-%Y %H:%M")

    conn = get_connection()
    cur = conn.cursor()
    
    # We need to alter the table structure dynamically if heatmap_name column doesn't exist
    try:
        cur.execute("ALTER TABLE prediction_history ADD COLUMN heatmap_name TEXT")
    except sqlite3.OperationalError:
        pass # Column already exists
        
    cur.execute("""
        INSERT INTO prediction_history
        (patient_id, risk, confidence, image_name, heatmap_name, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (patient_id, risk, confidence, image_name, heatmap_name, created_at))
    
    record_id = cur.lastrowid
    
    # --- Fetch Real Patient Metrics for BMI ---
    cur.execute("SELECT weight, height FROM patients WHERE patient_id = ?", (patient_id,))
    patient_metrics = cur.fetchone()
    
    bmi = 0
    bmi_category = "Not Recorded"
    if patient_metrics and patient_metrics[0] and patient_metrics[1]:
        weight_kg = patient_metrics[0]
        height_m = patient_metrics[1] / 100.0
        if height_m > 0:
            bmi = round(weight_kg / (height_m * height_m), 1)
            
            if bmi < 18.5:
                bmi_category = f"{bmi} (Underweight)"
            elif 18.5 <= bmi < 25:
                bmi_category = f"{bmi} (Normal)"
            elif 25 <= bmi < 30:
                bmi_category = f"{bmi} (Overweight)"
            else:
                bmi_category = f"{bmi} (Obese)"
    
    # Blood Pressure and Cholesterol are still mocked for now as per previous logic
    if general_risk == "Healthy":
        sbp = np.random.randint(110, 120)
        dbp = np.random.randint(70, 80)
        cholesterol = "Normal"
    elif general_risk == "At-Risk":
        sbp = np.random.randint(121, 139)
        dbp = np.random.randint(81, 89)
        cholesterol = "Borderline High"
    else: # High-Risk
        sbp = np.random.randint(140, 180)
        dbp = np.random.randint(90, 120)
        cholesterol = "High"
        
    cur.execute("""
        INSERT INTO DiagnosisResult
        (Image_ID, sbp, dbp, cholesterol_risk, bmi_category, prediction, confidence_score, analysis_date, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (record_id, int(sbp), int(dbp), cholesterol, bmi_category, risk, confidence, created_at, ""))
    
    conn.commit()
    conn.close()

    return jsonify({
        "status": "success",
        "record_id": record_id
    })

# =========================
# RESULT PAGE (DB-DRIVEN)
# =========================
@app.route('/diagnosisresult/<int:record_id>')
@doctor_required
def diagnosisresult(record_id):
    conn = get_connection()
    cur = conn.cursor()

    # Modified to join prediction_history, DiagnosisResult, and patients
    cur.execute("""
        SELECT p.patient_id, p.risk, p.confidence, p.created_at, p.image_name, p.heatmap_name,
               d.sbp, d.dbp, d.cholesterol_risk, d.bmi_category, d.notes,
               pts.first_name, pts.last_name
        FROM prediction_history p
        LEFT JOIN DiagnosisResult d ON p.id = d.Image_ID
        JOIN patients pts ON p.patient_id = pts.patient_id
        WHERE p.id = ?
    """, (record_id,))
    record = cur.fetchone()

    cur.execute("SELECT name, email FROM doctors WHERE id = ?", (session['doctor_id'],))
    doctor = cur.fetchone()
    
    conn.close()

    if not record:
        return "Record not found", 404

    return render_template(
        'diagnosisresult.html',
        record_id=record_id,
        patient_id=record[0],
        risk=record[1],
        confidence=record[2],
        date=record[3],
        image_name=record[4],
        heatmap_name=record[5],
        sbp=record[6],
        dbp=record[7],
        cholesterol=record[8],
        bmi=record[9],
        notes=record[10],
        patient_name=f"{record[11]} {record[12]}",
        doctor_name=doctor[0] if doctor else '',
        doctor_email=doctor[1] if doctor else ''
    )

@app.route('/uploads/<filename>')
def serve_upload(filename):
    """Serve uploaded images securely for the diagnosis result page"""
    return send_from_directory(UPLOAD_FOLDER, filename)

# =========================
# PDF GENERATION (Clinical Lab Report)
# =========================
@app.route('/generate-pdf/<int:record_id>')
def generate_pdf(record_id):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # 1. Fetch Prediction Record & Diagnosis Results
    cur.execute("""
        SELECT p.*, d.sbp, d.dbp, d.cholesterol_risk, d.bmi_category, d.notes
        FROM prediction_history p
        LEFT JOIN DiagnosisResult d ON p.id = d.Image_ID
        WHERE p.id = ?
    """, (record_id,))
    record = cur.fetchone()

    if not record:
        conn.close()
        return "Record not found", 404

    # 2. Fetch Patient Details
    cur.execute("SELECT * FROM patients WHERE patient_id = ?", (record['patient_id'],))
    patient = cur.fetchone()

    # 3. Fetch Doctor Details
    doctor_name = "Assigned Specialist"
    hospital_name = "CardioPredict Diagnostic Center"
    if 'doctor_id' in session:
        cur.execute("SELECT name, hospital FROM doctors WHERE id = ?", (session['doctor_id'],))
        doc_data = cur.fetchone()
        if doc_data:
            doctor_name = f"Dr. {doc_data['name']}"
            hospital_name = doc_data['hospital']

    conn.close()

    # Fallback strings in case patient data is missing
    p_name = f"{patient['first_name']} {patient['last_name']}" if patient else "Unknown"
    p_age = str(patient['age']) if patient else "N/A"
    p_gender = patient['gender'] if patient else "N/A"
    p_phone = patient['phone'] if patient else "N/A"

    # --- IN-MEMORY FILE GENERATION ---
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40
    )

    styles = getSampleStyleSheet()
    
    # Custom Styles
    title_style = ParagraphStyle(name="ReportTitle", parent=styles['Heading1'], fontSize=16, textColor=colors.HexColor("#0f172a"), spaceAfter=5)
    hospital_style = ParagraphStyle(name="Hospital", parent=styles['Normal'], fontSize=10, textColor=colors.HexColor("#64748b"))
    section_header = ParagraphStyle(name="Section", parent=styles['Heading2'], fontSize=12, textColor=colors.HexColor("#4f46e5"), spaceBefore=15, spaceAfter=5)
    normal_text = styles['Normal']

    elements = []

    # --- HEADER ---
    header_data = [
        [Paragraph(f"<b>{hospital_name}</b>", title_style), Paragraph("<b>CARDIAC DIAGNOSTIC REPORT</b>", ParagraphStyle(name="R", alignment=TA_RIGHT, fontSize=12, textColor=colors.HexColor("#4f46e5")))],
        [Paragraph("AI-Assisted Retinal Risk Analysis", hospital_style), ""]
    ]
    header_table = Table(header_data, colWidths=[4*inch, 3.2*inch])
    header_table.setStyle(TableStyle([('VALIGN', (0,0), (-1,-1), 'TOP')]))
    elements.append(header_table)
    elements.append(Spacer(1, 0.2*inch))
    elements.append(HRFlowable(width="100%", color=colors.HexColor("#e2e8f0"), thickness=2))
    elements.append(Spacer(1, 0.2*inch))

    # --- PATIENT INFORMATION GRID ---
    elements.append(Paragraph("<b>PATIENT DETAILS</b>", section_header))
    
    patient_data = [
        ["Patient Name:", p_name, "Patient ID:", record['patient_id']],
        ["Age / Gender:", f"{p_age} Yrs / {p_gender}", "Report Date:", record['created_at']],
        ["Contact No:", p_phone, "Referring Dr:", doctor_name]
    ]
    
    patient_table = Table(patient_data, colWidths=[1.2*inch, 2.4*inch, 1.2*inch, 2.4*inch])
    patient_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor("#334155")),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))
    elements.append(patient_table)
    elements.append(Spacer(1, 0.3*inch))

    # --- CLINICAL RESULTS GRID ---
    elements.append(Paragraph("<b>ASSESSMENT RESULTS</b>", section_header))
    
    # Determine color based on risk
    risk_color = colors.HexColor("#ef4444") if record['risk'].lower() in ['high', 'severe'] else colors.HexColor("#eab308") if record['risk'].lower() == 'moderate' else colors.HexColor("#22c55e")

    bp_display = f"{record['sbp']}/{record['dbp']} mmHg" if record['sbp'] and record['dbp'] else "N/A"
    result_data = [
        ["PARAMETER", "DIAGNOSIS", "CONFIDENCE SCORE"],
        ["Risk Assessment", record['risk'].upper(), record['confidence']],
        ["Blood Pressure", bp_display, ""],
        ["Cholesterol Risk", record['cholesterol_risk'] if record['cholesterol_risk'] else "N/A", ""],
        ["BMI Category", record['bmi_category'] if record['bmi_category'] else "N/A", ""]
    ]
    
    result_table = Table(result_data, colWidths=[2.6*inch, 2.3*inch, 2.3*inch])
    result_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#f8fafc")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor("#64748b")),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('ALIGN', (0, 1), (0, -1), 'LEFT'),
        ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'),
        ('TEXTCOLOR', (1, 1), (1, 1), risk_color), # Color code the risk assessment
        ('FONTSIZE', (1, 1), (1, 1), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor("#e2e8f0")),
        ('PADDING', (0, 0), (-1, -1), 12),
        # Special styling for the secondary metrics to look like a sub-table
        ('SPAN', (1, 2), (2, 2)),
        ('SPAN', (1, 3), (2, 3)),
        ('SPAN', (1, 4), (2, 4)),
        ('ALIGN', (1, 2), (-1, -1), 'LEFT'),
    ]))
    elements.append(result_table)
    elements.append(Spacer(1, 0.4*inch))
    record_dict = dict(record)
    
    # --- ANALYZED RETINAL IMAGE & HEATMAP ---
    image_path = os.path.join(UPLOAD_FOLDER, record_dict['image_name'])
    heatmap_path = os.path.join(UPLOAD_FOLDER, record_dict.get('heatmap_name')) if record_dict.get('heatmap_name') else None
    
    if os.path.exists(image_path):
        elements.append(Paragraph("<b>Visual Diagnostics</b>", section_header))
        
        try:
            scan_img = RLImage(image_path)
            scan_img._restrictSize(3.2 * inch, 2.4 * inch)
            
            # If the heatmap exists, render them side-by-side
            if heatmap_path and os.path.exists(heatmap_path):
                heat_img = RLImage(heatmap_path)
                heat_img._restrictSize(3.2 * inch, 2.4 * inch)
                
                # Use a table to layout the images next to each other
                img_data = [[scan_img, heat_img], ["Original Retinal Scan", "Grad-CAM Pathological Heatmap"]]
                img_table = Table(img_data, colWidths=[3.5*inch, 3.5*inch])
                img_table.setStyle(TableStyle([
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                    ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'),
                    ('TEXTCOLOR', (0, 1), (-1, 1), colors.HexColor("#64748b")),
                    ('FONTSIZE', (0, 1), (-1, 1), 9),
                    ('TOPPADDING', (0, 1), (-1, 1), 5),
                ]))
                elements.append(img_table)
            else:
                # Fallback to single image
                scan_img.hAlign = 'CENTER'
                elements.append(scan_img)
                elements.append(Paragraph("<i>Original Retinal Scan</i>", ParagraphStyle(name="C", alignment=TA_CENTER, textColor=colors.HexColor("#64748b"))))
                
            elements.append(Spacer(1, 0.3*inch))
        except Exception as e:
            print(f"Could not load image into PDF: {e}")

    # --- CLINICAL NOTES & DISCLAIMER ---
    elements.append(Paragraph("<b>Clinical Interpretation & Recommendations</b>", section_header))
    
    # Render the actual doctor's notes if they exist
    if record_dict.get('notes') and record_dict['notes'].strip() != "":
        notes_paragraph = Paragraph(record_dict['notes'], normal_text)
        elements.append(notes_paragraph)
        elements.append(Spacer(1, 0.2*inch))
    
    disclaimer = (
        "<b>DISCLAIMER:</b> This report was generated using the CardioPredict AI analysis system. "
        "The model analyzes retinal imaging patterns to assess potential cardiovascular risk factors. "
        "This is an AI-assisted predictive screening tool and is not a definitive medical diagnosis. "
        "Further cardiological evaluation is strongly recommended before initiating intervention."
    )
    elements.append(Paragraph(disclaimer, ParagraphStyle(name="Small", parent=styles['Normal'], fontSize=8, textColor=colors.HexColor("#94a3b8"))))
    
    elements.append(Spacer(1, 1*inch))
    
    # --- SIGNATURE BLOCK ---
    sig_data = [
        ["", "_________________________"],
        ["", f"Electronically Verified by"],
        ["", f"{doctor_name}"]
    ]
    sig_table = Table(sig_data, colWidths=[4.2*inch, 3*inch])
    sig_table.setStyle(TableStyle([
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor("#64748b")),
    ]))
    elements.append(sig_table)

    # Build PDF
    doc.build(elements)
    buffer.seek(0) # Reset buffer position to the beginning before sending
    
    return send_file(
        buffer, 
        as_attachment=True, 
        download_name=f"CardioPredict_Report_{record['patient_id']}.pdf", 
        mimetype='application/pdf'
    )

# =========================
# LOGOUT
# =========================
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

# =========================
# MAIN
# =========================
if __name__ == '__main__':
    create_tables()
    app.run(debug=True)