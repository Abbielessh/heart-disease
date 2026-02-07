# 🏥 Heart Disease Prediction System

A comprehensive web-based healthcare management system that uses machine learning to predict heart disease risk and facilitates communication between patients, doctors, and administrators.

## 📋 Project Overview

This Flask-based application provides:
- **Heart Disease Prediction**: ML-powered risk assessment using patient health metrics
- **Patient Management**: Patient registration, profile management, and health records
- **Doctor Consultation**: Real-time chat system between patients and assigned doctors
- **Admin Dashboard**: Patient-doctor assignment and system oversight
- **Report Generation**: Visual health reports with graphs and PDF export
- **Auto-Training ML Model**: Automatically retrains the model if version incompatibility is detected

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation Steps

#### 1. Clone or Download the Project
```bash
cd "d:\Final Year Projects\All 3 CVD project\Heart-disease-system"
```

#### 2. Create Virtual Environment
```bash
# Create virtual environment
python -m venv venv
```

#### 3. Activate Virtual Environment

**For Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**For Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

**For Linux/Mac:**
```bash
source venv/bin/activate
```

> **Note**: If you get an execution policy error in PowerShell, run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

#### 4. Install Required Libraries
```bash
pip install -r requirements.txt
```

#### 5. Run the Application
```bash
python app.py
```

The application will:
- Check if the ML model exists and is compatible
- Auto-retrain the model if needed (first run or version mismatch)
- Start the Flask server at `http://127.0.0.1:5000`

#### 6. Access the Application
Open your web browser and navigate to:
```
http://127.0.0.1:5000
```

## 🔐 Login Credentials

### Admin Login
- **Admin ID**: `admin`
- **Password**: `adminpassword`
- **Access**: Admin dashboard, patient-doctor assignment, system management

### Doctor Login
To add doctors, you need to add entries to `doctors.csv` file with format:
```csv
email,password
doctor1@example.com,password123
doctor2@example.com,password456
```

**Example Doctor Credentials** (if already in system):
- **Email**: `doctor@hospital.com`
- **Password**: `doctor123`

### Patient Login
Patients need to sign up first:
1. Click on "Sign Up" on the login page
2. Fill in the registration form
3. After registration, login with your email and password

**Test Patient** (if already in system):
- **Email**: Patient's registered email
- **Password**: Patient's chosen password

## 📱 Features by User Role

### 👨‍⚕️ Admin Features
- View all active patients requesting consultation
- View all registered doctors
- Assign patients to specific doctors
- Manage patient-doctor relationships
- Monitor system activity

### 🩺 Doctor Features
- View assigned patients
- Access patient health records and test results
- View heart disease prediction results
- Chat with patients in real-time
- Provide consultations and prescriptions
- Review patient health metrics and graphs

### 👤 Patient Features
- Register and create account
- Perform heart disease risk assessment
- View personalized health reports with graphs
- Request doctor consultation
- Chat with assigned doctor
- Download health reports as PDF
- Update personal information
- View prediction history

## 📊 Heart Disease Prediction Parameters

The system analyzes the following health metrics:
- Age
- Gender
- Chest Pain Type (4 types)
- Resting Blood Pressure
- Cholesterol Level
- Fasting Blood Sugar
- Resting ECG Results
- Maximum Heart Rate
- Exercise Induced Angina
- ST Depression (Oldpeak)
- Slope of Peak Exercise ST Segment
- Number of Major Vessels
- Thalassemia

## 🛠️ Technology Stack

- **Backend**: Flask (Python)
- **Machine Learning**: scikit-learn, Random Forest Classifier
- **Data Processing**: pandas, NumPy
- **Visualization**: matplotlib
- **PDF Generation**: fpdf
- **Security**: bcrypt (password hashing)
- **Data Storage**: CSV files

## 📁 Project Structure

```
Heart-disease-system/
├── app.py                          # Main Flask application
├── model.joblib                    # Trained ML model (auto-generated)
├── requirements.txt                # Python dependencies
├── templates/                      # HTML templates
│   ├── login.html
│   ├── signup.html
│   ├── dashboard.html
│   ├── doctor_dashboard.html
│   ├── admin_dashboard.html
│   ├── heart_disease.html
│   ├── report.html
│   ├── patient_consult.html
│   └── ... (other templates)
└── CSV files/                      # Data storage
    ├── patients.csv
    ├── doctors.csv
    ├── heart_disease.csv
    ├── patient_active.csv
    └── chat.csv
```

## 🔄 Workflow

1. **Patient Registration** → Patient creates account
2. **Health Assessment** → Patient completes heart disease questionnaire
3. **ML Prediction** → System analyzes data and predicts risk
4. **Report Generation** → Patient views results with visual graphs
5. **Consultation Request** → Patient requests doctor consultation
6. **Admin Assignment** → Admin assigns patient to available doctor
7. **Doctor Review** → Doctor reviews patient data and reports
8. **Communication** → Doctor and patient chat for consultation
9. **Follow-up** → Patient can download reports and track health

## 🚨 Troubleshooting

### Model Loading Error
The system automatically handles this. If you see:
```
⚠ Model loading failed: AttributeError
🔄 Auto-retraining model with current environment...
```
This is normal on first run or after updates. The system will train a new compatible model.

### Port Already in Use
If port 5000 is busy, modify the last line in `app.py`:
```python
app.run(debug=True, port=5001)  # Use different port
```

### Virtual Environment Issues
Make sure you've activated the virtual environment before running:
```powershell
.\venv\Scripts\Activate.ps1
```
You should see `(venv)` at the beginning of your command prompt.

## 📝 Notes

- All patient data is stored in CSV files
- First run will download and train the ML model (may take 1-2 minutes)
- Keep the Flask server running while using the application
- Press `Ctrl+C` in terminal to stop the server

## 🔒 Security Notice

This is a development version. For production deployment:
- Change the `secret_key` in app.py
- Use a proper database instead of CSV files
- Implement proper password hashing for all users
- Add HTTPS/SSL encryption
- Add input validation and sanitization

## 👥 Support

For issues or questions about this project, please contact the development team.

---

**Version**: 1.0  
**Last Updated**: February 2026
