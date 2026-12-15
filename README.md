# 🫀 CardioPredict — Retinal CVD Detection System

A Flask-based web application that uses **Deep Learning** to predict cardiovascular disease (CVD) risk from retinal fundus images. The system leverages the relationship between retinal vasculature patterns and cardiovascular health to provide non-invasive, AI-powered screening.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [Usage](#usage)
- [Role-Based Access](#role-based-access)
- [Screenshots](#screenshots)
- [License](#license)

---

## 🔬 Overview

CardioPredict is a multi-role healthcare platform that enables doctors to register patients, upload retinal scan images, and receive AI-powered cardiovascular risk predictions. The system classifies retinal images into **5 categories** of cardiovascular health:

| Class | Description |
|-------|-------------|
| **Healthy** | No signs of cardiovascular abnormalities |
| **Mild Disease** | Early-stage vascular changes detected |
| **Moderate Disease** | Noticeable vascular abnormalities present |
| **Severe Disease** | Significant cardiovascular indicators |
| **Heart Attack** | Critical cardiovascular risk indicators |

---

## ✨ Features

### 🤖 AI & Diagnostics
- **Deep Learning Prediction** — Custom CNN model for retinal image classification
- **Grad-CAM Heatmaps** — Visual explanations highlighting regions influencing the AI's prediction
- **Confidence Scoring** — Probability scores for each prediction class
- **PDF Report Generation** — Professional downloadable diagnosis reports via ReportLab

### 👨‍⚕️ Doctor Portal
- Secure registration with **email OTP verification**
- Admin-approved onboarding with certificate upload
- Patient management (register, edit, delete)
- Retinal image upload and AI diagnosis
- Full prediction history with detailed results
- Forgot password flow with OTP verification
- Profile management

### 🧑‍🤝‍🧑 Patient Portal
- Secure login with hashed passwords
- Personal dashboard with health metrics (BMI, weight, height)
- View diagnosis history and detailed results
- Download PDF reports of past diagnoses

### 🛡️ Admin Panel
- Doctor approval/rejection workflow
- View doctor certificates and credentials
- Manage all doctors and patients
- System-wide statistics dashboard

### 🔒 Security
- Password hashing with Werkzeug
- Role-based access control (Admin, Doctor, Patient decorators)
- Session management with cache control headers
- Secure file upload handling

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Backend** | Python 3.x, Flask |
| **Database** | SQLite3 |
| **ML Framework** | TensorFlow / Keras |
| **Image Processing** | OpenCV, Pillow |
| **PDF Generation** | ReportLab |
| **Authentication** | Werkzeug Security |
| **Email** | SMTP (Gmail) |
| **Frontend** | HTML5, CSS3, Jinja2 Templates |

---

## 📁 Project Structure

```
cardio-23.1.pythonflask/
│
├── cardio/                         # Main Flask application
│   ├── app.py                      # Application routes & logic (~1500 lines)
│   ├── database.py                 # Database schema & connection
│   ├── cardiopredict.db            # SQLite database
│   ├── test_gradcam.py             # Grad-CAM testing utility
│   ├── static/
│   │   ├── css/style.css           # Application styles
│   │   └── images/                 # Static assets
│   └── templates/                  # Jinja2 HTML templates
│       ├── index.html              # Landing page
│       ├── adminlogin.html         # Admin login
│       ├── admindashboard.html     # Admin dashboard
│       ├── admin_users.html        # Admin user management
│       ├── admin_view_doctor.html  # Doctor details view
│       ├── doctorlogin.html        # Doctor login
│       ├── doctorregister.html     # Doctor registration
│       ├── doctordashboard.html    # Doctor dashboard
│       ├── doctorpatients.html     # Patient management
│       ├── doctoreditpatient.html  # Edit patient info
│       ├── doctorhistory.html      # Doctor prediction history
│       ├── doctorprofile.html      # Doctor profile view
│       ├── doctorupdateprofile.html# Edit doctor profile
│       ├── patientlogin.html       # Patient login
│       ├── patientregister.html    # Patient registration (by doctor)
│       ├── patientdashboard.html   # Patient dashboard
│       ├── patienthistory.html     # Patient prediction history
│       ├── patientprofile.html     # Patient profile view
│       ├── patientupdateprofile.html# Edit patient profile
│       ├── uploadimage.html        # Retinal image upload
│       ├── diagnosisresult.html    # AI prediction results + Grad-CAM
│       ├── verify_otp.html         # OTP verification
│       ├── view_doctor.html        # Public doctor view
│       ├── doctor_forgot_password.html
│       ├── doctor_reset_verify.html
│       └── doctor_new_password.html
│
├── cardio_model.h5                 # Trained CNN model (~6MB)
├── class_names.json                # Class label mapping
├── train_model.py                  # Model training script
├── evaluate_model.py               # Model evaluation script
├── evaluation_results.txt          # Evaluation metrics output
├── confusion_matrix.png            # Confusion matrix visualization
├── .gitignore
└── README.md
```

---

## 🧠 Model Architecture

The system uses a **Custom Convolutional Neural Network (CNN)** built with TensorFlow/Keras:

```
Input (224 × 224 × 3)
    ↓
Data Augmentation (RandomFlip + RandomRotation)
    ↓
Rescaling (0–1 normalization)
    ↓
Conv Block 1: Conv2D(32) → BatchNorm → MaxPool
    ↓
Conv Block 2: Conv2D(64) → BatchNorm → MaxPool
    ↓
Conv Block 3: Conv2D(128) → BatchNorm → MaxPool
    ↓
Conv Block 4: Conv2D(256) → BatchNorm → MaxPool
    ↓
GlobalAveragePooling2D
    ↓
Dense(256) → Dropout(0.5)
    ↓
Dense(128) → Dropout(0.5)
    ↓
Dense(5, softmax) → Output
```

**Training Configuration:**
- **Optimizer:** Adam (lr=0.001)
- **Loss:** Categorical Crossentropy
- **Epochs:** 100 (with EarlyStopping, patience=25)
- **Class Weighting:** Applied to handle dataset imbalance
- **Checkpointing:** Best model saved based on validation accuracy

---

## 📊 Dataset

The dataset contains **3,662 retinal fundus images** across 5 classes:

| Class | Images | Distribution |
|-------|--------|-------------|
| Healthy | 1,805 | 49.3% |
| Moderate Disease | 999 | 27.3% |
| Mild Disease | 370 | 10.1% |
| Heart Attack | 295 | 8.1% |
| Severe Disease | 193 | 5.3% |

> **Note:** The dataset is not included in this repository due to size constraints. Class weights are applied during training to compensate for the imbalanced distribution.

---

## 📈 Model Performance

**Overall Accuracy: 78.73%**

### Per-Class Metrics

| Class | Precision | Recall | F1-Score | Accuracy |
|-------|-----------|--------|----------|----------|
| Healthy | 0.969 | 0.977 | 0.973 | 97.7% |
| Heart Attack | 0.508 | 0.573 | 0.538 | 57.3% |
| Mild Disease | 0.544 | 0.743 | 0.628 | 74.3% |
| Moderate Disease | 0.780 | 0.573 | 0.661 | 57.3% |
| Severe Disease | 0.384 | 0.539 | 0.448 | 53.9% |

### Confusion Matrix

| Actual ↓ / Predicted → | Healthy | Heart Attack | Mild Disease | Moderate | Severe |
|------------------------|---------|-------------|-------------|----------|--------|
| **Healthy** | **1763** | 2 | 36 | 2 | 2 |
| **Heart Attack** | 5 | **169** | 23 | 66 | 32 |
| **Mild Disease** | 24 | 14 | **275** | 47 | 10 |
| **Moderate Disease** | 26 | 112 | 166 | **572** | 123 |
| **Severe Disease** | 1 | 36 | 6 | 46 | **104** |

---

## ⚙️ Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mohammedlahan/cardio-23.1.pythonflask.git
   cd cardio-23.1.pythonflask
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment:**
   ```bash
   # Windows
   .venv\Scripts\activate

   # macOS/Linux
   source .venv/bin/activate
   ```

4. **Install dependencies:**
   ```bash
   pip install flask tensorflow opencv-python pillow reportlab werkzeug numpy
   ```

5. **Run the application:**
   ```bash
   cd cardio
   python app.py
   ```

6. **Open in browser:**
   ```
   http://127.0.0.1:5000
   ```

---

## 🚀 Usage

### Default Admin Credentials
```
Username: admin
Password: admin123
```

### Workflow
1. **Admin** logs in and approves registered doctors
2. **Doctor** registers → verifies email via OTP → waits for admin approval
3. **Doctor** logs in → registers patients → uploads retinal images for diagnosis
4. **AI Model** analyzes the retinal image and returns:
   - Risk classification (5 categories)
   - Confidence score
   - Grad-CAM heatmap visualization
   - Additional cardiovascular metrics (BP, cholesterol risk, BMI)
5. **Patient** logs in → views diagnosis history → downloads PDF reports

---

## 👥 Role-Based Access

| Role | Capabilities |
|------|-------------|
| **Admin** | Approve/reject doctors, view credentials, manage all users, system stats |
| **Doctor** | Register patients, upload images, view predictions, manage patient records, generate reports |
| **Patient** | View personal dashboard, access diagnosis history, download PDF reports |

---

## 🏗️ Retraining the Model

If you have the dataset, you can retrain the model:

```bash
# Update the DATASET_DIR path in train_model.py
python train_model.py
```

To evaluate the model:
```bash
python evaluate_model.py
```

---

## 📄 License

This project is developed for academic/research purposes.

---

## 👥 Project Team

- **Mohammed Lahan**
- **Abin Mohammed**
- **Arysree Nellithodi**
- **Naseem Sabah**

---

> ⚠️ **Disclaimer:** This tool is intended for research and educational purposes only. It is not a substitute for professional medical diagnosis. Always consult a qualified healthcare professional for medical advice.
