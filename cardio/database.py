import sqlite3
from werkzeug.security import generate_password_hash

DB_NAME = "cardiopredict.db"

def get_connection():
    return sqlite3.connect(DB_NAME)

def create_tables():
    conn = get_connection()
    cur = conn.cursor()

    # 1. Admin table
    cur.execute("""
    CREATE TABLE IF NOT EXISTS admin (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT
    )
    """)

    # --- ADD THIS LOGIC HERE ---
    # Check if the admin already exists so we don't create it twice
    cur.execute("SELECT * FROM admin WHERE username = ?", ("admin",))
    if not cur.fetchone():
        # Hash the password for security
        hashed_password = generate_password_hash("admin123") 
        cur.execute("INSERT INTO admin (username, password) VALUES (?, ?)", ("admin", hashed_password))
        print("Restricted admin account created.")
    # ---------------------------

# 2. Doctors table (reg_no removed)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS doctors (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT UNIQUE,
        gender TEXT,
        phone TEXT,
        hospital TEXT,
        qualification TEXT,
        specialization TEXT,
        password TEXT,
        status TEXT DEFAULT 'pending',
        certificate_file TEXT
    )
    """)


    # Patients table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS patients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT UNIQUE,
        doctor_id INTEGER,
        first_name TEXT,
        last_name TEXT,
        email TEXT UNIQUE,
        password TEXT,
        phone TEXT,
        age INTEGER,
        gender TEXT,
        weight REAL,
        height REAL,
        address TEXT,
        medical_history TEXT,
        FOREIGN KEY(doctor_id) REFERENCES doctors(id)
        )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS prediction_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT,
        risk TEXT,
        confidence TEXT,
        image_name TEXT,
        created_at TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS DiagnosisResult (
        Result_ID INTEGER PRIMARY KEY AUTOINCREMENT,
        Image_ID INTEGER,
        sbp INTEGER,
        dbp INTEGER,
        cholesterol_risk TEXT,
        bmi_category TEXT,
        prediction TEXT,
        confidence_score TEXT,
        analysis_date TEXT,
        notes TEXT,
        FOREIGN KEY(Image_ID) REFERENCES prediction_history(id)
    )
    """)

    conn.commit()
    conn.close()
