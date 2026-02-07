import csv
from flask import request, render_template, redirect, url_for, flash
from flask import Flask, request, session, redirect, url_for, render_template
import matplotlib
import bcrypt
from flask import Flask, render_template, request, redirect, url_for, session, send_file
import pandas as pd
import joblib
import os
from fpdf import FPDF
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
import random
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'your_secret_key')

# Admin credentials from environment
ADMIN_ID = os.getenv('ADMIN_ID', 'admin')
ADMIN_PASSWORD = os.getenv('ADMIN_PASSWORD', 'adminpassword')
# Function to train a new model


def train_new_model():
    """Train a new heart disease prediction model compatible with current scikit-learn version"""
    print("\n" + "="*60)
    print("🔄 Training new model compatible with current scikit-learn...")
    print("="*60)

    try:
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler

        # Priority 1: Try to load local Cardiovascular Dataset
        local_dataset = "Cardiovascular_Disease_Dataset.csv"
        if os.path.exists(local_dataset):
            try:
                df = pd.read_csv(local_dataset)
                print(f"✓ Loaded local dataset: {local_dataset}")

                # Map your dataset columns to standard feature names
                column_mapping = {
                    'patientid': None,  # Remove this
                    'age': 'age',
                    'gender': 'gender',
                    'chestpain': 'cp',
                    'restingBP': 'trestbps',
                    'serumcholestrol': 'chol',
                    'fastingbloodsugar': 'fbs',
                    'restingrelectro': 'restecg',
                    'maxheartrate': 'thalach',
                    'exerciseangia': 'exang',
                    'oldpeak': 'oldpeak',
                    'slope': 'slope',
                    'noofmajorvessels': 'ca',
                    'target': 'target'
                }

                # Drop patientid column
                if 'patientid' in df.columns:
                    df = df.drop(columns=['patientid'])

                # Rename columns to standard names
                rename_dict = {k: v for k, v in column_mapping.items(
                ) if v is not None and k in df.columns}
                df = df.rename(columns=rename_dict)

                df = df.dropna()
                print(f"  Samples: {len(df)}")
                print(f"  Features: {len(df.columns) - 1}")  # -1 for target

            except Exception as e:
                print(f"⚠ Error loading local dataset: {e}")
                print("  Falling back to UCI Cleveland dataset...")
                df = None
        else:
            print(f"⚠ Local dataset not found: {local_dataset}")
            print("  Falling back to UCI Cleveland dataset...")
            df = None

        # Priority 2: Fall back to UCI Heart Disease dataset
        if df is None:
            try:
                url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
                columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

                df = pd.read_csv(url, names=columns, na_values='?')
                df = df.dropna()
                df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
                print("✓ Loaded UCI Cleveland Heart Disease dataset")

            except Exception as e:
                print(f"⚠ Could not load UCI dataset: {e}")
                print("  Creating synthetic training data...")
                df = None

        # Priority 3: Fall back to synthetic data
        if df is None:
            print("  Creating synthetic training data...")

            # Create synthetic dataset
            np.random.seed(42)
            n_samples = 500

            df = pd.DataFrame({
                'age': np.random.randint(30, 80, n_samples),
                'sex': np.random.randint(0, 2, n_samples),
                'cp': np.random.randint(0, 4, n_samples),
                'trestbps': np.random.randint(90, 200, n_samples),
                'chol': np.random.randint(150, 400, n_samples),
                'fbs': np.random.randint(0, 2, n_samples),
                'restecg': np.random.randint(0, 3, n_samples),
                'thalach': np.random.randint(70, 200, n_samples),
                'exang': np.random.randint(0, 2, n_samples),
                'oldpeak': np.random.uniform(0, 6, n_samples),
                'slope': np.random.randint(0, 3, n_samples),
                'ca': np.random.randint(0, 4, n_samples),
            })

            df['target'] = ((df['age'] > 55) | (df['chol'] > 240) |
                            (df['trestbps'] > 140) | (df['oldpeak'] > 2)).astype(int)

            print("✓ Created synthetic dataset with 12 features")

        # Define the exact 12 features that match the form
        feature_columns = ['age', 'gender', 'cp', 'trestbps', 'chol', 'fbs',
                           'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca']

        # Ensure all required columns exist
        available_features = [
            col for col in feature_columns if col in df.columns]
        print(f"  Using features: {available_features}")

        if len(available_features) < 12:
            print(
                f"  Warning: Only {len(available_features)} features available, expected 12")

        X = df[available_features]
        y = df['target']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_scaled, y_train)

        # Evaluate
        from sklearn.metrics import accuracy_score
        y_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)

        # Save model
        joblib.dump(model, 'model.joblib')
        # Save feature names for later use
        joblib.dump(available_features, 'feature_names.joblib')
        print(f"✓ Model trained successfully (Accuracy: {accuracy:.4f})")
        print(f"✓ Model saved as 'model.joblib'")
        print(f"✓ Features saved as 'feature_names.joblib'")
        print("="*60 + "\n")

        return model

    except Exception as e:
        print(f"✗ Error training model: {e}")
        print("  The application will run without prediction capability.")
        print("="*60 + "\n")
        return None


# Load or train model
print("\n🏥 Heart Disease Prediction System - Starting...")
model = None

try:
    print("📦 Loading model...")
    model = joblib.load("model.joblib")
    print("✓ Model loaded successfully!\n")

except (FileNotFoundError, AttributeError, ValueError, ModuleNotFoundError) as e:
    print(f"⚠ Model loading failed: {type(e).__name__}")

    if isinstance(e, FileNotFoundError):
        print("  Reason: model.joblib file not found")
    else:
        print("  Reason: Model was trained with incompatible scikit-learn version")

    print("\n🔄 Auto-retraining model with current environment...")
    model = train_new_model()

    if model is not None:
        print("✅ Ready to serve predictions!\n")
    else:
        print("⚠ Running in limited mode (prediction disabled)\n")

# CSV Files
PATIENTS_CSV = 'patients.csv'
DOCTORS_CSV = 'doctors.csv'
HEART_DISEASE_CSV = 'heart_disease.csv'
PATIENT_CONSULTANT_CSV = 'patient_consultant.csv'
DOCTOR_CONSULTANT_CSV = 'doctor_consultant.csv'
PATIENT_ACTIVE_CSV = 'patient_active.csv'
FINAL_CONSULT_CSV = 'chat.csv'

# Ensure CSV files exist


def initialize_csv(file, columns):
    if not os.path.exists(file) or os.stat(file).st_size == 0:
        df = pd.DataFrame(columns=columns)
        df.to_csv(file, index=False)


initialize_csv(FINAL_CONSULT_CSV, [
               'patient_id', 'patient_name', 'doctor_id', 'message', 'sender', 'timestamp'])
initialize_csv(PATIENTS_CSV, ['patient_id', 'name',
               'age', 'gender', 'email', 'password'])
initialize_csv(DOCTORS_CSV, ['email', 'password'])

initialize_csv(HEART_DISEASE_CSV, ['patient_id', 'age', 'gender', 'chest_pain', 'resting_bp', 'cholesterol',
               'fasting_bs', 'rest_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])
# initialize_csv(PATIENT_CONSULTANT_CSV, ['patient_id', 'message'])
initialize_csv(PATIENT_CONSULTANT_CSV, [
               'patient_id', 'name', 'age', 'gender', 'email'])
initialize_csv(DOCTOR_CONSULTANT_CSV, [
               'doctor_id', 'patient_id', 'timestamp', 'message'])
initialize_csv(PATIENT_ACTIVE_CSV, ['patient_id', 'name', 'age', 'email', 'gender',
               'message', 'result', 'report', 'assigned_status', 'doctor_assigned'])


@app.route('/')
def home():
    return render_template('login.html')

# Patient Signup
# @app.route('/signup', methods=['GET', 'POST'])
# def signup():
#     if request.method == 'POST':
#         name = request.form['name']
#         age = int(request.form['age'])
#         gender = request.form['gender']
#         email = request.form['email']
#         password = request.form['password']

#         df = pd.read_csv(PATIENTS_CSV)
#         patient_id = len(df) + 1
#         df.loc[len(df)] = [patient_id, name, age, gender, email, password]
#         df.to_csv(PATIENTS_CSV, index=False)
#         return redirect(url_for('home'))
    # return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        # Check if the file exists and is not empty
        if not os.path.exists(PATIENTS_CSV) or os.stat(PATIENTS_CSV).st_size == 0:
            return "No patient data available. Please try again later."

        # Read the CSV file into a DataFrame
        df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)

        # If the dataframe is empty (no data), handle the situation
        if df_patients.empty:
            return "No patient data available. Please try again later."

        # Attempt to find the user based on email and password
        user = df_patients[(df_patients['email'] == email)
                           & (df_patients['password'] == password)]

        if not user.empty:
            session['user'] = user.iloc[0]['patient_id']  # Store Patient ID
            session['name'] = user.iloc[0]['name']  # Store Patient Name
            return redirect(url_for('dashboard'))
        else:
            return "Invalid credentials. Please try again."

    return render_template('login.html')


@app.route('/doctor_login', methods=['POST'])
def doctor_login():
    email = request.form['email']
    password = request.form['password']

    # Read CSV file containing doctors' information
    df = pd.read_csv(DOCTORS_CSV)

    # Find the doctor by matching the email
    user = df[df['email'] == email]

    if not user.empty:
        # Extract the stored password from the CSV
        stored_password = user['password'].values[0]

        # Check if the entered password matches the stored password (without hashing)
        if password == stored_password:
            session['doctor'] = email
            return redirect(url_for('doctor_dashboard'))

    return 'Invalid credentials', 400  # Add a proper error message and status code


# Patient Dashboard
@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('home'))
    return render_template('dashboard.html')

# @app.route('/doctor_dashboard')
# def doctor_dashboard():
#     if 'doctor' not in session:
#         return redirect(url_for('home'))

#     doctor_email = session['doctor']  # Assuming the doctor's email is stored in the session

#     try:
#         df = pd.read_csv(PATIENT_ACTIVE_CSV)
#     except (FileNotFoundError, pd.errors.EmptyDataError):
#         df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'email', 'gender', 'message', 'result', 'report', 'assigned_status', 'doctor_assigned'])

#     # Filter patients whose 'doctor_assigned' matches the logged-in doctor's email
#     assigned_patients = df[df['doctor_assigned'] == doctor_email]

#     # Check if there are assigned patients
#     if assigned_patients.empty:
#         no_patients_message = "No patients are assigned to you at the moment."
#     else:
#         no_patients_message = None

#     # Pass the patients data, doctor's email, and the no_patients_message
#     return render_template('doctor_dashboard.html',
#                            patients=assigned_patients.to_dict(orient='records'),
#                            doctor_email=doctor_email,
#                            no_patients_message=no_patients_message)


@app.route('/doctor_dashboard')
def doctor_dashboard():
    if 'doctor' not in session:
        return redirect(url_for('home'))

    doctor_email = session['doctor']

    try:
        df = pd.read_csv(PATIENT_ACTIVE_CSV)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'email', 'gender',
                          'message', 'result', 'report', 'assigned_status', 'doctor_assigned'])

    # Filter patients assigned to this doctor
    assigned_patients = df[df['doctor_assigned'] == doctor_email]

    # Check if there are assigned patients
    if assigned_patients.empty:
        no_patients_message = "No patients are assigned to you at the moment."
    else:
        no_patients_message = None

    return render_template('doctor_dashboard.html',
                           patients=assigned_patients.to_dict(
                               orient='records'),
                           doctor_email=doctor_email,
                           no_patients_message=no_patients_message)


@app.route('/patient_consultation/<patient_id>')
def patient_consultation(patient_id):
    # Load the heart disease data from the CSV
    try:
        heart_disease_df = pd.read_csv(HEART_DISEASE_CSV)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        heart_disease_df = pd.DataFrame(columns=['patient_id', 'age', 'gender', 'chest_pain', 'resting_bp', 'cholesterol',
                                        'fasting_bs', 'rest_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])

    # Find the heart disease details for the specific patient
    patient_heart_disease = heart_disease_df[heart_disease_df['patient_id'] == patient_id]

    if patient_heart_disease.empty:
        no_heart_disease_message = "No heart disease records found for this patient."
    else:
        no_heart_disease_message = None

    return render_template('patient_c.html',
                           patient_id=patient_id,
                           heart_disease=patient_heart_disease.to_dict(
                               orient='records'),
                           no_heart_disease_message=no_heart_disease_message)


# # Heart Disease Prediction
# @app.route('/heart_disease', methods=['GET', 'POST'])
# def heart_disease():
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)  # Ensure patient_id is treated as a string

#     if request.method == 'POST':
#         patient_id = request.form.get('patient_id')

#         if patient_id not in df_patients['patient_id'].values:
#             return "Error: Patient not found. Please check the Patient ID."

#         patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#         data = [request.form[key] for key in ['chest_pain', 'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels']]
#         result = model.predict([list(map(int, data))])[0]

#         # Ensure data aligns with CSV columns
#         df = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
#         new_row = pd.DataFrame([[patient_id, patient['name'], patient['age'], patient['gender']] + list(map(str, data)) + [str(result)]], columns=df.columns)
#         df = pd.concat([df, new_row], ignore_index=True)
#         df.to_csv(HEART_DISEASE_CSV, index=False)

#         return render_template('report.html', result=result)
#     return render_template('heart_disease.html', patients=df_patients.to_dict(orient='records'))


# Consultation Request
# @app.route('/consult_request')
# def consult_request():
#     if 'user' not in session:
#         return redirect(url_for('home'))
#     df = pd.read_csv(PATIENTS_CSV)
#     user = df[df['patient_id'] == session['user']]
#     df_active = pd.read_csv(PATIENT_ACTIVE_CSV)
#     df_active.loc[len(df_active)] = user.iloc[0]
#     df_active.to_csv(PATIENT_ACTIVE_CSV, index=False)
#     return redirect(url_for('dashboard'))


# Generate Unique Patient ID
def generate_patient_id():
    return "PA" + str(random.randint(100000, 999999))

# Signup


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'GET':
        return render_template('signup.html')
    name = request.form['name']
    age = request.form['age']
    gender = request.form['gender']
    email = request.form['email']
    password = request.form['password']

    df = pd.read_csv(PATIENTS_CSV)
    patient_id = generate_patient_id()

    new_entry = pd.DataFrame(
        [[patient_id, name, age, gender, email, password]], columns=df.columns)
    df = pd.concat([df, new_entry], ignore_index=True)
    df.to_csv(PATIENTS_CSV, index=False)

    return redirect(url_for('home'))


# # Heart Disease Prediction
# @app.route('/heart_disease', methods=['GET', 'POST'])
# def heart_disease():
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
#     patient_id = session['user']

#     if patient_id not in df_patients['patient_id'].values:
#         return "Error: Patient not found. Please check the Patient ID."

#     patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#     # Ensure heart_disease.csv exists and is initialized
#     if not os.path.exists(HEART_DISEASE_CSV) or os.stat(HEART_DISEASE_CSV).st_size == 0:
#         df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
#                                    'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
#                                    'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])
#         df.to_csv(HEART_DISEASE_CSV, index=False)
#     else:
#         try:
#             df = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
#         except pd.errors.EmptyDataError:
#             df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
#                                        'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
#                                        'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])
#             df.to_csv(HEART_DISEASE_CSV, index=False)

#     if request.method == 'POST':
#         data = [int(request.form[key]) for key in ['chest_pain', 'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels']]
#         result = int(model.predict([data])[0])

#         df = pd.read_csv(HEART_DISEASE_CSV)
#         new_row = pd.DataFrame({col: [val] for col, val in zip(df.columns, [patient_id, patient['name'], patient['age'], patient['gender']] + list(map(str, data)) + [str(result)])})
#         df = pd.concat([df, new_row], ignore_index=True)
#         df.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)
#         df.to_csv(HEART_DISEASE_CSV, index=False)

#         return render_template('report.html', result=result, patient_id=patient_id, patient_name=patient['name'])

#     return render_template('heart_disease.html', patient=patient)


# @app.route('/heart_disease', methods=['GET', 'POST'])
# def heart_disease():
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
#     patient_id = session['user']

#     if patient_id not in df_patients['patient_id'].values:
#         return "Error: Patient not found. Please check the Patient ID."

#     patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#     # Ensure heart_disease.csv exists and is initialized if empty
#     if not os.path.exists(HEART_DISEASE_CSV) or os.stat(HEART_DISEASE_CSV).st_size == 0:
#         # Initialize the file with column headers if it doesn't exist or is empty
#         df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
#                                    'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
#                                    'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])
#         df.to_csv(HEART_DISEASE_CSV, index=False)
#     else:
#         try:
#             # Try reading the CSV file
#             df = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
#         except pd.errors.EmptyDataError:
#             # Handle the case where the file is empty
#             df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
#                                        'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
#                                        'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])

#     if request.method == 'POST':
#         # Get form data and ensure patient ID exists
#         patient_id = request.form.get('patient_id')
#         if patient_id not in df_patients['patient_id'].values:
#             return "Error: Patient not found. Please check the Patient ID."

#         patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#         # Collect input data and ensure all values are present
#         data = []
#         for key in ['age', 'gender', 'chest_pain', 'resting_bp', 'cholesterol', 'fasting_bs',
#                     'rest_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels']:
#             try:
#                 data.append(int(request.form[key]))
#             except ValueError:
#                 return f"Invalid input for {key}. Please provide valid data."

#         # Predict heart disease (Assuming `model` is preloaded somewhere in your code)
#         result = int(model.predict([data])[0])

#         # Add prediction result to the heart_disease CSV
#         df = pd.read_csv(HEART_DISEASE_CSV)
#         new_row = pd.DataFrame({col: [val] for col, val in zip(df.columns,
#                                                                [patient_id, str(patient['name']), patient['age'], patient['gender']] +
#                                                                list(map(str, data)) + [str(result)])})
#         df = pd.concat([df, new_row], ignore_index=True)

#         # Remove duplicates by patient_id, keeping the last entry
#         df.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)
#         df.to_csv(HEART_DISEASE_CSV, index=False)

#         # Return the report page with the result
#         return render_template('report.html', result=result, patient_id=patient_id, patient_name=patient['name'])

#     # Render the heart disease form page
#     return render_template('heart_disease.html', patient=patient)


@app.route('/heart_disease', methods=['GET', 'POST'])
def heart_disease():
    if 'user' not in session:
        return redirect(url_for('home'))

    df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
    patient_id = session['user']

    if patient_id not in df_patients['patient_id'].values:
        return "Error: Patient not found. Please check the Patient ID."

    patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

    # Ensure heart_disease.csv exists and is initialized if empty
    if not os.path.exists(HEART_DISEASE_CSV) or os.stat(HEART_DISEASE_CSV).st_size == 0:
        # Initialize the file with column headers if it doesn't exist or is empty
        df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
                                   'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
                                   'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])
        df.to_csv(HEART_DISEASE_CSV, index=False)
    else:
        try:
            # Try reading the CSV file
            df = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
        except pd.errors.EmptyDataError:
            # Handle the case where the file is empty
            df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
                                       'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
                                       'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])

    if request.method == 'POST':
        # Get form data and ensure patient ID exists
        patient_id = request.form.get('patient_id')
        if patient_id not in df_patients['patient_id'].values:
            return "Error: Patient not found. Please check the Patient ID."

        patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]
        # Collect input data and map to model features
        form_to_model = {
            'age': 'age',
            'gender': 'gender',
            'chest_pain': 'cp',
            'resting_bp': 'trestbps',
            'cholesterol': 'chol',
            'fasting_bs': 'fbs',
            'rest_ecg': 'restecg',
            'max_hr': 'thalach',
            'exercise_angina': 'exang',
            'oldpeak': 'oldpeak',
            'slope': 'slope',
            'vessels': 'ca'
        }

        data_dict = {}
        for form_key, model_key in form_to_model.items():
            value = request.form[form_key].strip()
            if not value:
                return f"Invalid input for {form_key}. Please provide valid data."
            try:
                data_dict[model_key] = float(value)
            except ValueError:
                return f"Invalid numeric value for {form_key}."

        # Load feature names used during training
        try:
            feature_names = joblib.load('feature_names.joblib')
        except:
            feature_names = ['age', 'gender', 'cp', 'trestbps', 'chol', 'fbs',
                             'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca']

        # Create prediction array in the correct order
        data = [data_dict[feat] for feat in feature_names]

        # Predict heart disease
        if model is None:
            return "Error: Machine learning model is not available. Please restart the application or contact the administrator."

        result = int(model.predict([data])[0])

        # Add prediction result to the heart_disease CSV
        # Ensure correct data types
        df = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
        new_row = pd.DataFrame({
            'patient_id': [patient_id],
            'name': [str(patient['name'])],
            'age': [data[0]],
            'gender': [data[1]],
            'chest_pain': [data[2]],
            'resting_bp': [data[3]],
            'cholesterol': [data[4]],
            'fasting_bs': [data[5]],
            'rest_ecg': [data[6]],
            'max_hr': [data[7]],
            'exercise_angina': [data[8]],
            'oldpeak': [data[9]],
            'slope': [data[10]],
            'vessels': [data[11]],
            'result': [str(result)]
        })

        # Append new row to the dataframe
        df = pd.concat([df, new_row], ignore_index=True)

        # Remove duplicates by patient_id, keeping the last entry
        df.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)

        # Save the updated dataframe to CSV
        df.to_csv(HEART_DISEASE_CSV, index=False)

        # Return the report page with the result
        return render_template('report.html', result=result, patient_id=patient_id, patient_name=patient['name'])

    # Render the heart disease form page
    return render_template('heart_disease.html', patient=patient)


# # Heart Disease Prediction
# @app.route('/heart_disease', methods=['GET', 'POST'])
# def heart_disease():
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
#     patient_id = session['user']

#     if patient_id not in df_patients['patient_id'].values:
#         return "Error: Patient not found. Please check the Patient ID."

#     patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#     # Ensure heart_disease.csv exists and is initialized
#     if not os.path.exists(HEART_DISEASE_CSV) or os.stat(HEART_DISEASE_CSV).st_size == 0:
#         df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
#                                    'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
#                                    'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])
#         df.to_csv(HEART_DISEASE_CSV, index=False)

#     else:
#         try:
#             df = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
#         except pd.errors.EmptyDataError:
#             df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
#                                        'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
#                                        'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])


#     if request.method == 'POST':
#         patient_id = request.form.get('patient_id')
#         if patient_id not in df_patients['patient_id'].values:
#             return "Error: Patient not found. Please check the Patient ID."

#         patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#         data = [int(request.form[key]) for key in ['age', 'gender', 'chest_pain', 'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels']]
#         result = int(model.predict([data])[0])

#         df = pd.read_csv(HEART_DISEASE_CSV)
#         new_row = pd.DataFrame({col: [val] for col, val in zip(df.columns, [patient_id, patient['name'], patient['age'], patient['gender']] + list(map(str, data)) + [str(result)])})
#         df = pd.concat([df, new_row], ignore_index=True)
#         df.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)
#         df.to_csv(HEART_DISEASE_CSV, index=False)

#         return render_template('report.html', result=result, patient_id=patient_id, patient_name=patient['name'])
#     return render_template('heart_disease.html', patient=patient)

@app.route('/report', methods=['GET'])
def report():
    if 'user' not in session:
        return redirect(url_for('home'))

    patient_id = session['user']

    # Read the heart_disease.csv to get the result for the specific patient
    if os.path.exists(HEART_DISEASE_CSV):
        df_heart_disease = pd.read_csv(HEART_DISEASE_CSV, dtype=str)

        # Ensure the patient_id exists in the heart_disease CSV
        if patient_id in df_heart_disease['patient_id'].values:
            # Retrieve the row of the specific patient
            patient_data = df_heart_disease[df_heart_disease['patient_id']
                                            == patient_id].iloc[0]
            result = int(patient_data['result'])  # Get the result (0 or 1)
        else:
            result = None  # No result found for the patient
    else:
        result = None  # No heart disease data file exists

    # Pass the result to the template
    return render_template('report.html', result=result)


@app.route('/edit_account', methods=['GET', 'POST'])
def edit_account():
    if 'user' not in session:
        return redirect(url_for('home'))

    df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
    patient_id = session['user']

    if patient_id not in df_patients['patient_id'].values:
        return "Error: Patient not found."

    patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

    if request.method == 'POST':
        new_name = request.form.get('name')
        new_age = request.form.get('age')
        new_gender = request.form.get('gender')
        new_email = request.form.get('email')

        # Update patients.csv
        df_patients.loc[df_patients['patient_id'] == patient_id, [
            'name', 'age', 'gender', 'email']] = [new_name, new_age, new_gender, new_email]
        df_patients.drop_duplicates(
            subset=['patient_id'], keep='last', inplace=True)
        df_patients.to_csv(PATIENTS_CSV, index=False)

        # Update heart_disease.csv only if the patient has performed a scan
        if os.path.exists(HEART_DISEASE_CSV):
            try:
                df_heart_disease = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
                if not df_heart_disease.empty and patient_id in df_heart_disease['patient_id'].values:
                    df_heart_disease.loc[df_heart_disease['patient_id'] == patient_id, [
                        'name', 'age', 'gender']] = [new_name, new_age, new_gender]
                    df_heart_disease.drop_duplicates(
                        subset=['patient_id'], keep='last', inplace=True)
                    df_heart_disease.to_csv(HEART_DISEASE_CSV, index=False)
            except pd.errors.EmptyDataError:
                pass  # Skip updating if the file is empty

        return redirect(url_for('dashboard'))

    return render_template('edit_account.html', patient=patient)


# # Edit Account
# @app.route('/edit_account', methods=['GET', 'POST'])
# def edit_account():
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
#     patient_id = session['user']

#     if patient_id not in df_patients['patient_id'].values:
#         return "Error: Patient not found."

#     patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#     if request.method == 'POST':
#         new_name = request.form.get('name')
#         new_age = request.form.get('age')
#         new_gender = request.form.get('gender')
#         new_email = request.form.get('email')

#         # Update patients.csv
#         df_patients.loc[df_patients['patient_id'] == patient_id, ['name', 'age', 'gender', 'email']] = [new_name, new_age, new_gender, new_email]
#         df_patients.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)
#         df_patients.to_csv(PATIENTS_CSV, index=False)

#         # Update heart_disease.csv only if the patient has performed a scan
#         if os.path.exists(HEART_DISEASE_CSV):
#             try:
#                 df_heart_disease = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
#                 if not df_heart_disease.empty and patient_id in df_heart_disease['patient_id'].values:
#                     df_heart_disease.loc[df_heart_disease['patient_id'] == patient_id, ['name', 'age', 'gender']] = [new_name, new_age, new_gender]
#                     df_heart_disease.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)
#                     df_heart_disease.to_csv(HEART_DISEASE_CSV, index=False)
#             except pd.errors.EmptyDataError:
#                 pass  # Skip updating if the file is empty

#         return redirect(url_for('dashboard'))

#     return render_template('edit_account.html', patient=patient)


# Doctor Prescription
@app.route('/send_prescription', methods=['POST'])
def send_prescription():
    if 'doctor' not in session:
        return redirect(url_for('home'))
    patient_id = request.form['patient_id']
    message = request.form['message']
    df = pd.read_csv(DOCTOR_CONSULTANT_CSV)
    df.loc[len(df)] = [session['doctor'], patient_id, message]
    df.to_csv(DOCTOR_CONSULTANT_CSV, index=False)
    return redirect(url_for('doctor_dashboard'))


# @app.route('/report')
# def report():
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     df_patients = pd.read_csv(PATIENTS_CSV)
#     df = pd.read_csv(HEART_DISEASE_CSV)

#     # Ensure 'name' column exists by merging with patients.csv
#     if 'name' not in df.columns:
#         df = df.merge(df_patients[['patient_id', 'name']], on='patient_id', how='left')

#     # Select only required columns
#     patients = df[['patient_id', 'name']].drop_duplicates().to_dict(orient='records')

#     return render_template('report_list.html', patients=patients)


# Generate Report for Selected Patient
@app.route('/generate_report')
def generate_report(patient_id):
    df_patients = pd.read_csv(PATIENTS_CSV)
    df = pd.read_csv(HEART_DISEASE_CSV)

    # Merge patient details
    df = df.merge(df_patients[['patient_id', 'name']],
                  on='patient_id', how='left')
    user_reports = df[df['patient_id'] == patient_id]

    if user_reports.empty:
        return "No report available for this patient."

    latest_report = user_reports.iloc[-1]

    # Generate Bar Graph
    plt.figure()
    latest_report[['resting_bp', 'cholesterol', 'max_hr', 'oldpeak']].plot(
        kind='bar', color=['blue', 'green', 'red', 'purple'])
    plt.title("Health Metrics")
    plt.xlabel("Metrics")
    plt.ylabel("Values")
    bar_buf = io.BytesIO()
    plt.savefig(bar_buf, format='png')
    bar_buf.seek(0)
    graph_bar = base64.b64encode(bar_buf.getvalue()).decode('utf-8')
    plt.close()

    # Generate Line Graph
    plt.figure()
    user_reports[['resting_bp', 'cholesterol', 'max_hr', 'oldpeak']].plot(
        kind='line', marker='o')
    plt.title("Health Trends Over Time")
    plt.xlabel("Record")
    plt.ylabel("Values")
    line_buf = io.BytesIO()
    plt.savefig(line_buf, format='png')
    line_buf.seek(0)
    graph_line = base64.b64encode(line_buf.getvalue()).decode('utf-8')
    plt.close()

    return render_template('report.html', patient=latest_report, graph_bar=graph_bar, graph_line=graph_line)


# # Heart Disease Prediction
# @app.route('/heart_disease', methods=['GET', 'POST'])
# def heart_disease():
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
#     patient_id = session['user']

#     if patient_id not in df_patients['patient_id'].values:
#         return "Error: Patient not found. Please check the Patient ID."

#     patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#     # Ensure heart_disease.csv exists and is initialized
#     if not os.path.exists(HEART_DISEASE_CSV) or os.stat(HEART_DISEASE_CSV).st_size == 0:
#         df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
#                                    'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
#                                    'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])
#         df.to_csv(HEART_DISEASE_CSV, index=False)
#     else:
#         try:
#             df = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
#         except pd.errors.EmptyDataError:
#             df = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'chest_pain',
#                                        'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg',
#                                        'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels', 'result'])
#             df.to_csv(HEART_DISEASE_CSV, index=False)

#     if request.method == 'POST':
#         data = [int(request.form[key]) for key in ['chest_pain', 'resting_bp', 'cholesterol', 'fasting_bs', 'rest_ecg', 'max_hr', 'exercise_angina', 'oldpeak', 'slope', 'vessels']]
#         result = int(model.predict([data])[0])

#         df = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
#         new_row = pd.DataFrame([{col: val for col, val in zip(df.columns, [patient_id, patient['name'], patient['age'], patient['gender']] + list(map(str, data)) + [str(result)])}])
#         df = pd.concat([df, new_row], ignore_index=True)
#         df.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)
#         df.to_csv(HEART_DISEASE_CSV, index=False)

#         return render_template('report.html', result=result, patient_id=patient_id, patient_name=patient['name'])

#     return render_template('heart_disease.html', patient=patient)


matplotlib.use('Agg')  # Use non-GUI backend to prevent errors


matplotlib.use('Agg')  # Non-GUI backend for Flask


# 📌 **Graph Generation Function**
def generate_graph(figure):
    buf = io.BytesIO()
    figure.savefig(buf, format='png')
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode('utf-8')

# 📌 **Function to Generate All Graphs & Return Encoded Data**


def generate_patient_graphs(patient_data):
    latest_report = patient_data.iloc[-1]

    metrics = {
        "Resting BP": int(latest_report["resting_bp"]),
        "Cholesterol": int(latest_report["cholesterol"]),
        "Max Heart Rate": int(latest_report["max_hr"]),
        "ST Depression": float(latest_report["oldpeak"])
    }

    normal_values = {
        "Resting BP": 120,
        "Cholesterol": 200,
        "Max Heart Rate": 160,
        "ST Depression ": 1.0
    }

    # **1️⃣ Bar Chart: Abnormal vs Normal Health Metrics**
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    labels = list(metrics.keys())
    patient_values = list(metrics.values())
    normal_vals = list(normal_values.values())

    x = range(len(labels))
    ax1.bar(x, patient_values, width=0.4,
            label="Patient", color="red", alpha=0.7)
    ax1.bar(x, normal_vals, width=0.4,
            label="Normal", color="green", alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15)
    ax1.set_ylabel("Values")
    ax1.set_title("Abnormal vs Normal Health Metrics")
    ax1.legend()
    graph_bar = generate_graph(fig1)
    plt.close(fig1)

    # **2️⃣ Line Chart: Vital Sign Trends**
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.plot(labels, patient_values, marker='o', linestyle='-', color="blue")
    ax2.set_ylabel("Values")
    ax2.set_title("Vital Sign Trends")
    ax2.grid(True)
    graph_line = generate_graph(fig2)
    plt.close(fig2)

    # **3️⃣ Scatter Plot: Heart Rate vs Age**
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    ax3.scatter(patient_data["age"], patient_data["max_hr"],
                c="blue", alpha=0.7, label="Patients")
    ax3.set_xlabel("Age")
    ax3.set_ylabel("Max Heart Rate")
    ax3.set_title("Heart Rate vs Age Distribution")
    ax3.legend()
    graph_scatter = generate_graph(fig3)
    plt.close(fig3)

    return graph_bar, graph_line, graph_scatter


@app.route('/download_report')
def download_report():
    if 'user' not in session:
        return redirect(url_for('home'))

    df = pd.read_csv(HEART_DISEASE_CSV)
    patient_id = session['user']
    patient_data = df[df['patient_id'] == patient_id]

    if patient_data.empty:
        return "No report available. Please perform a prediction first."

    # Generate Graphs
    graph_bar, graph_line, graph_scatter = generate_patient_graphs(
        patient_data)

    latest_report = patient_data.iloc[-1]

    return render_template('report2.html',
                           patient_id=latest_report['patient_id'],
                           patient_name=latest_report['name'],
                           patient_age=latest_report['age'],
                           patient_gender=latest_report['gender'],
                           blood_pressure=latest_report["resting_bp"],
                           cholesterol=latest_report["cholesterol"],
                           max_hr=latest_report["max_hr"],
                           result=latest_report['result'],
                           graph_bar=graph_bar,
                           graph_line=graph_line,
                           graph_scatter=graph_scatter)

# 📄 **Generate PDF Report**


@app.route('/generate_pdf')
def generate_pdf():
    if 'user' not in session:
        return redirect(url_for('home'))

    df = pd.read_csv(HEART_DISEASE_CSV)
    patient_id = session['user']
    patient_data = df[df['patient_id'] == patient_id]

    if patient_data.empty:
        return "No report available. Please perform a prediction first."

    # Generate Graphs (Now Available in Both Report & PDF)
    graph_bar, graph_line, graph_scatter = generate_patient_graphs(
        patient_data)

    latest_report = patient_data.iloc[-1]

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.cell(200, 10, txt="Heart Disease Prediction Report", ln=True, align='C')
    pdf.ln(10)

    # Patient Information Table
    pdf.set_font("Arial", style="B", size=12)
    pdf.cell(50, 10, "Patient Details", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.cell(
        200, 10, txt=f"Patient ID: {latest_report['patient_id']}", ln=True)
    pdf.cell(200, 10, txt=f"Name: {latest_report['name']}", ln=True)
    pdf.cell(200, 10, txt=f"Age: {latest_report['age']}", ln=True)
    pdf.cell(200, 10, txt=f"Gender: {latest_report['gender']}", ln=True)
    pdf.cell(
        200, 10, txt=f"Blood Pressure: {latest_report['resting_bp']}", ln=True)
    pdf.cell(
        200, 10, txt=f"Cholesterol: {latest_report['cholesterol']}", ln=True)
    pdf.cell(
        200, 10, txt=f"Max Heart Rate: {latest_report['max_hr']}", ln=True)
    pdf.cell(
        200, 10, txt=f"Diagnosis: {'Positive' if latest_report['result'] == '1' else 'Negative'}", ln=True)
    # Save graphs as images for PDF embedding
    graph_images = {
        "graph_bar.png": graph_bar,
        "graph_line.png": graph_line,
        "graph_scatter.png": graph_scatter
    }

    for filename, img_data in graph_images.items():
        with open(filename, "wb") as img_file:
            img_file.write(base64.b64decode(img_data))
        pdf.image(filename, x=10, w=180)

    pdf_file = "patient_report.pdf"
    pdf.output(pdf_file)

    return send_file(pdf_file, as_attachment=True)


# @app.route('/download_report')
# def download_report():
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     # Read patient details
#     df = pd.read_csv(HEART_DISEASE_CSV)
#     patient_id = session['user']
#     patient_data = df[df['patient_id'] == patient_id]

#     if patient_data.empty:
#         return "No report available. Please perform a prediction first."

#     latest_report = patient_data.iloc[-1]  # Get latest report for patient

#     # Extract relevant metrics
#     metrics = {
#         "Resting BP": int(latest_report["resting_bp"]),
#         "Cholesterol": int(latest_report["cholesterol"]),
#         "Max Heart Rate": int(latest_report["max_hr"]),
#         "ST Depression (Oldpeak)": float(latest_report["oldpeak"])
#     }

#     normal_values = {
#         "Resting BP": 120,
#         "Cholesterol": 200,
#         "Max Heart Rate": 160,
#         "ST Depression (Oldpeak)": 1.0
#     }

#     def generate_plotly_graph(fig):
#         buf = io.BytesIO()
#         fig.write_image(buf, format="png")
#         buf.seek(0)
#         return base64.b64encode(buf.getvalue()).decode('utf-8')

#     # 1️⃣ Bar Graph: Abnormal vs Normal Health Metrics
#     fig1 = go.Figure()
#     fig1.add_trace(go.Bar(x=list(metrics.keys()), y=list(metrics.values()), name="Patient", marker_color="red"))
#     fig1.add_trace(go.Bar(x=list(normal_values.keys()), y=list(normal_values.values()), name="Normal", marker_color="green"))
#     fig1.update_layout(title="Abnormal vs Normal Health Metrics", barmode="group", xaxis_title="Metrics", yaxis_title="Values")
#     graph_bar1 = generate_plotly_graph(fig1)

#     # 2️⃣ Pie Chart: Heart Disease Risk Factors
#     risk_factor_count = sum([1 for key in metrics if metrics[key] > normal_values[key]])
#     fig2 = go.Figure(data=[go.Pie(labels=["Risk Factors Present", "Healthy Metrics"],
#                                   values=[risk_factor_count, len(metrics) - risk_factor_count],
#                                   hole=0.4, marker=dict(colors=["red", "green"]))])
#     fig2.update_layout(title="Heart Disease Risk Breakdown")
#     graph_pie1 = generate_plotly_graph(fig2)

#     # 3️⃣ Bar Graph: Vital Sign Comparison
#     fig3 = go.Figure()
#     fig3.add_trace(go.Bar(x=["Resting BP", "Cholesterol", "Max HR"], y=[metrics["Resting BP"], metrics["Cholesterol"], metrics["Max Heart Rate"]], marker_color=["blue", "orange", "purple"]))
#     fig3.update_layout(title="Vital Sign Comparison", xaxis_title="Vitals", yaxis_title="Values")
#     graph_bar2 = generate_plotly_graph(fig3)

#     # 4️⃣ Pie Chart: Age Distribution of Heart Attack Patients
#     age = int(latest_report["age"])
#     if age < 40:
#         values_pie2 = [60, 30, 10]
#     elif 40 <= age <= 60:
#         values_pie2 = [20, 60, 20]
#     else:
#         values_pie2 = [10, 30, 60]

#     fig4 = go.Figure(data=[go.Pie(labels=["Young (Under 40)", "Middle Age (40-60)", "Elderly (60+)"],
#                                   values=values_pie2, hole=0.3, marker=dict(colors=["blue", "orange", "red"]))])
#     fig4.update_layout(title="Age Distribution of Heart Attack Patients")
#     graph_pie2 = generate_plotly_graph(fig4)

#     return render_template('report2.html',
#                            patient_id=latest_report['patient_id'],
#                            patient_name=latest_report['name'],
#                            patient_age=latest_report['age'],
#                            result=latest_report['result'],
#                            graph_bar1=graph_bar1,
#                            graph_bar2=graph_bar2,
#                            graph_pie1=graph_pie1,
#                            graph_pie2=graph_pie2)


@app.route('/login_admin', methods=['POST'])
def login_admin():
    admin_id = request.form['admin_id']
    password = request.form['password']
    if admin_id == ADMIN_ID and password == ADMIN_PASSWORD:
        session['admin'] = True
        return redirect(url_for('admin_dashboard'))
    return 'Invalid Admin Credentials'


@app.route('/edit_doctor_password', methods=['GET', 'POST'])
def edit_doctor_password():
    if request.method == 'POST':
        doctor_email = request.form['doctor_email']
        old_password = request.form['old_password']
        new_password = request.form['new_password']
        confirm_new_password = request.form['confirm_new_password']

        if new_password != confirm_new_password:
            return "New passwords do not match."

        # Read the doctor CSV file
        doctors_df = pd.read_csv(DOCTORS_CSV)

        # Find the doctor by email
        doctor = doctors_df[doctors_df['email'] == doctor_email]

        if doctor.empty:
            return "Doctor not found."

        if doctor['password'].values[0] != old_password:
            return "Old password is incorrect."

        # Update the password
        doctors_df.loc[doctors_df['email'] ==
                       doctor_email, 'password'] = new_password
        doctors_df.to_csv(DOCTORS_CSV, index=False)

        return "Doctor's password updated successfully."

    return render_template('edit_doctor_password.html')


FINAL_CONSULT_CSV = 'chat.csv'


# @app.route('/admin_patient_check')
# def admin_patient_check():
#     # Load the active patients CSV (assuming it's already loaded as `df_active`)
#     df_active = pd.read_csv(PATIENT_ACTIVE_CSV)

#     # Add a new column 'assigned_status' to indicate if a patient is assigned or not
#     df_active['assigned_status'] = df_active.apply(
#         lambda row: 'Doctor Assigned' if row.get('assigned_message') == 'Doctor Assigned' else 'Not Assigned', axis=1
#     )

#     # Now pass the processed DataFrame to the template
#     return render_template('admin_patient_check.html', patients=df_active)


# @app.route('/assign_patient_to_doctor', methods=['GET', 'POST'])
# def assign_patient_to_doctor():
#     if request.method == 'POST':
#         doctor_email = request.form['doctor_email']
#         patient_id = request.form['patient_id']

#         # Read the active patient data
#         if os.path.exists(PATIENT_ACTIVE_CSV):
#             df_active = pd.read_csv(PATIENT_ACTIVE_CSV, dtype=str)
#         else:
#             return "Error: Active patient data not found."

#         # Check if the patient exists in the active patients
#         patient = df_active[df_active['patient_id'] == patient_id]

#         if patient.empty:
#             return "Patient not found."

#         # Check if the doctor exists in the doctors CSV
#         if os.path.exists(DOCTORS_CSV):
#             df_doctors = pd.read_csv(DOCTORS_CSV, dtype=str)
#         else:
#             return "Error: Doctor data not found."

#         doctor = df_doctors[df_doctors['email'] == doctor_email]

#         if doctor.empty:
#             return "Doctor not found."

#         # Assign the doctor to the patient in the active patients CSV
#         df_active.loc[df_active['patient_id'] == patient_id, 'doctor_assigned'] = doctor_email
#         df_active.loc[df_active['patient_id'] == patient_id, 'assigned_message'] = "Doctor Assigned"

#         # Save the updated data back to the CSV
#         df_active.to_csv(PATIENT_ACTIVE_CSV, index=False)

#         # Store the assignment in the admin_assign.csv file
#         admin_assign_data = pd.DataFrame({
#             'doctor_email': [doctor_email],
#             'patient_id': [patient_id]
#         })

#         try:
#             admin_assign = pd.read_csv('admin_assign.csv')
#             admin_assign = pd.concat([admin_assign, admin_assign_data], ignore_index=True)
#         except FileNotFoundError:
#             admin_assign = admin_assign_data  # If the file doesn't exist, create it

#         admin_assign.to_csv('admin_assign.csv', index=False)

#         return redirect(url_for('admin_patient_check'))  # Redirect back to the admin page after assignment

#     # Retrieve the patient ID from the query parameters for GET request
#     patient_id = request.args.get('patient_id')

#     return render_template('assign_patient_to_doctor.html', patient_id=patient_id)


ADMIN_ASSIGN_CSV = 'admin_assign.csv'


# @app.route('/assign_patient_to_doctor', methods=['GET', 'POST'])
# def assign_patient_to_doctor():
#     if request.method == 'POST':
#         doctor_email = request.form['doctor_email']
#         patient_id = request.form['patient_id']

#         # Read the active patient data
#         if os.path.exists(PATIENT_ACTIVE_CSV):
#             df_active = pd.read_csv(PATIENT_ACTIVE_CSV, dtype=str)
#         else:
#             return "Error: Active patient data not found."

#         # Check if the patient exists in the active patients
#         patient = df_active[df_active['patient_id'] == patient_id]

#         if patient.empty:
#             flash("Patient not found.", "error")
#             return redirect(url_for('assign_patient_to_doctor', patient_id=patient_id))

#         # Check if the doctor exists in the doctors CSV
#         if os.path.exists(DOCTORS_CSV):
#             df_doctors = pd.read_csv(DOCTORS_CSV, dtype=str)
#         else:
#             return "Error: Doctor data not found."

#         doctor = df_doctors[df_doctors['email'] == doctor_email]

#         if doctor.empty:
#             flash("Doctor not found.", "error")
#             return redirect(url_for('assign_patient_to_doctor', patient_id=patient_id))

#         # Assign the doctor to the patient in the active patients CSV
#         df_active.loc[df_active['patient_id'] == patient_id, 'doctor_assigned'] = doctor_email
#         df_active.loc[df_active['patient_id'] == patient_id, 'assigned_status'] = "Doctor Assigned"

#         # Save the updated data back to the CSV
#         df_active.to_csv(PATIENT_ACTIVE_CSV, index=False)

#         # Store the assignment in the admin_assign.csv file
#         admin_assign_data = pd.DataFrame({
#             'doctor_email': [doctor_email],
#             'patient_id': [patient_id]
#         })

#         try:
#             admin_assign = pd.read_csv(ADMIN_ASSIGN_CSV)
#             admin_assign = pd.concat([admin_assign, admin_assign_data], ignore_index=True)
#         except FileNotFoundError:
#             admin_assign = admin_assign_data  # If the file doesn't exist, create it

#         admin_assign.to_csv(ADMIN_ASSIGN_CSV, index=False)

#         flash("Patient successfully assigned to the doctor.", "success")
#         return redirect(url_for('admin_dashboard'))  # Redirect back to the admin dashboard after assignment

#     # Get the list of doctors to show in the dropdown for GET request
#     if os.path.exists(DOCTORS_CSV):
#         df_doctors = pd.read_csv(DOCTORS_CSV, dtype=str)
#     else:
#         flash("Error: Doctor data not found.", "error")
#         return redirect(url_for('admin_dashboard'))

#     # Get the patient_id from the URL query parameter (GET request)
#     patient_id = request.args.get('patient_id')

#     return render_template('assign_patient_to_doctor.html', patient_id=patient_id, doctors=df_doctors)


@app.route('/assign_patient', methods=['POST'])
def assign_patient():
    # Get the patient ID and doctor email from the form submission
    # Use request.form.get() to avoid KeyError
    patient_id = request.form.get('patient_id')
    # Use request.form.get() to avoid KeyError
    doctor_email = request.form.get('doctor_email')

    # Ensure both patient_id and doctor_email are provided
    if not patient_id or not doctor_email:
        return "Error: Patient ID or Doctor Email is missing", 400

    # Load the patient data
    patients_df = pd.read_csv('patient_active.csv')

    # Find the row corresponding to the selected patient_id
    patient_index = patients_df[patients_df['patient_id'] == patient_id].index

    if not patient_index.empty:
        # Update the patient's assigned doctor and status
        patients_df.at[patient_index[0], 'assigned_status'] = 'Doctor Assigned'
        patients_df.at[patient_index[0], 'doctor_assigned'] = doctor_email

        # Save the updated data to the CSV file
        patients_df.to_csv('patient_active.csv', index=False)

        # Redirect back to the dashboard
        return redirect('/admin_dashboard')
    else:
        return "Error: Patient not found", 400


@app.route('/admin_dashboard')
def admin_dashboard():
    df_active = pd.read_csv('patient_active.csv')
    df_doctors = pd.read_csv('doctors.csv')

    print(df_doctors.head())  # Debugging line to check doctors data

    return render_template('admin_dashboard.html', patients=df_active, doctors=df_doctors)


@app.route('/admin_patient_check')
def admin_patient_check():
    # View Active Patients
    if os.path.exists(PATIENT_ACTIVE_CSV):
        df_active = pd.read_csv(PATIENT_ACTIVE_CSV, dtype=str)
    else:
        return "Error: Active patient data not found."

    return render_template('admin_patient_check.html', patients=df_active)

# @app.route('/assign_patient_to_doctor', methods=['GET', 'POST'])
# def assign_patient_to_doctor():
#     if request.method == 'POST':
#         doctor_email = request.form['doctor_email']
#         patient_id = request.form['patient_id']

#         # Read the active patient data
#         if os.path.exists(PATIENT_ACTIVE_CSV):
#             df_active = pd.read_csv(PATIENT_ACTIVE_CSV, dtype=str)
#         else:
#             return "Error: Active patient data not found."

#         # Check if the patient exists in the active patients
#         patient = df_active[df_active['patient_id'] == patient_id]

#         if patient.empty:
#             return "Patient not found."

#         # Check if the doctor exists in the doctors CSV
#         if os.path.exists(DOCTORS_CSV):
#             df_doctors = pd.read_csv(DOCTORS_CSV, dtype=str)
#         else:
#             return "Error: Doctor data not found."

#         doctor = df_doctors[df_doctors['email'] == doctor_email]

#         if doctor.empty:
#             return "Doctor not found."

#         # Assign the doctor to the patient in the active patients CSV
#         df_active.loc[df_active['patient_id'] == patient_id, 'doctor_assigned'] = doctor_email
#         df_active.loc[df_active['patient_id'] == patient_id, 'assigned_message'] = "Doctor Assigned"
#         df_active.loc[df_active['patient_id'] == patient_id, 'assigned_status'] = 'Assigned'

#         # Save the updated data back to the CSV
#         df_active.to_csv(PATIENT_ACTIVE_CSV, index=False)

#         # Store the assignment in the admin_assign.csv file
#         admin_assign_data = pd.DataFrame({
#             'doctor_email': [doctor_email],
#             'patient_id': [patient_id]
#         })

#         try:
#             admin_assign = pd.read_csv('admin_assign.csv')
#             admin_assign = pd.concat([admin_assign, admin_assign_data], ignore_index=True)
#         except FileNotFoundError:
#             admin_assign = admin_assign_data  # If the file doesn't exist, create it

#         admin_assign.to_csv('admin_assign.csv', index=False)

#         # Copy the assigned patient details into the doctor's active patient CSV file
#         doctor_active_csv = f"{doctor_email}_active_patients.csv"

#         if os.path.exists(doctor_active_csv):
#             df_doctor_active = pd.read_csv(doctor_active_csv, dtype=str)
#         else:
#             df_doctor_active = pd.DataFrame(columns=df_active.columns)  # Create an empty DataFrame with same columns

#         # Add the patient's details to the doctor's active CSV
#         patient_data = patient.iloc[0]  # Get the patient data from the dataframe
#         df_doctor_active = df_doctor_active.append(patient_data, ignore_index=True)

#         # Save the updated doctor's active patient data
#         df_doctor_active.to_csv(doctor_active_csv, index=False)

#         # Flash a success message and redirect back to the admin dashboard
#         flash("Patient successfully assigned to doctor!", "success")
#         return redirect(url_for('admin_dashboard'))  # Redirect back to the admin dashboard after assignment

#     # Retrieve the patient ID from the query parameters for GET request
#     patient_id = request.args.get('patient_id')

#     return render_template('assign_patient_to_doctor.html', patient_id=patient_id)


@app.route('/patient_table')
def patient_table():
    patients = pd.read_csv(PATIENTS_CSV)
    return render_template('admin_dashboard.html', patients=patients)


# Function to fetch patient data from CSV


def get_patient_data():
    patients = []
    with open('heart_disease.csv', mode='r') as file:
        csv_reader = csv.DictReader(file)
        for row in csv_reader:
            patients.append(row)  # Add each row to the patients list
    return patients
 # Path to the heart disease CSV file


@app.route('/patient_report', methods=['GET'])
def patient_report():
    if 'user' not in session:
        return redirect(url_for('home'))

    patient_id = session['user']  # Get the patient ID from the session

    # Load the heart_disease.csv to fetch patient details
    if os.path.exists(HEART_DISEASE_CSV):
        df_heart_disease = pd.read_csv(HEART_DISEASE_CSV, dtype=str)

        # Ensure the patient_id exists in the heart_disease CSV
        if patient_id in df_heart_disease['patient_id'].values:
            # Get the patient's details
            patient_data = df_heart_disease[df_heart_disease['patient_id']
                                            == patient_id].iloc[0]

            # Prepare patient details to pass to the template
            patient = {
                'patient_id': patient_data['patient_id'],
                'age': patient_data['age'],
                'gender': patient_data['gender'],
                'chest_pain': patient_data['chest_pain'],
                'resting_bp': patient_data['resting_bp'],
                'cholesterol': patient_data['cholesterol'],
                'fasting_bs': patient_data['fasting_bs'],
                'rest_ecg': patient_data['rest_ecg'],
                'max_hr': patient_data['max_hr'],
                'exercise_angina': patient_data['exercise_angina'],
                'oldpeak': patient_data['oldpeak'],
                'slope': patient_data['slope'],
                'vessels': patient_data['vessels'],
                # assuming 1 is Positive and 0 is Negative
                'result': 'Positive' if patient_data['result'] == '1' else 'Negative'
            }

            # Create a summary for the doctor
            summary = generate_summary(patient)

            # Pass the patient details and summary to the template
            return render_template('patient_report.html', patients=[patient], summary=summary)
        else:
            return "Patient data not found in heart disease records."
    else:
        return "Heart disease records not available."


def generate_summary(patient):
    """Generate a summary message based on the patient's condition."""

    result = patient['result']
    summary_message = ""

    if result == 'Positive':
        summary_message = f"Patient {patient['patient_id']} has been diagnosed with heart disease. Based on the following details, immediate medical attention is advised:\n"
        summary_message += f"- Age: {patient['age']} years\n"
        summary_message += f"- Gender: {patient['gender']}\n"
        summary_message += f"- Chest Pain: {patient['chest_pain']}\n"
        summary_message += f"- Resting Blood Pressure: {patient['resting_bp']} mmHg\n"
        summary_message += f"- Cholesterol: {patient['cholesterol']} mg/dL\n"
        summary_message += f"- Max Heart Rate: {patient['max_hr']} bpm\n"
        summary_message += f"- ST Depression (Oldpeak): {patient['oldpeak']}\n"
        summary_message += f"- Slope: {patient['slope']}\n"
        summary_message += f"- Vessels: {patient['vessels']}\n"
        summary_message += "Recommendation: Immediate consultation with a cardiologist and possible further diagnostic tests (ECG, angiography)."
    else:
        summary_message = f"Patient {patient['patient_id']} has been diagnosed as free from heart disease. Based on the following details, the patient appears to have a low risk of heart disease:\n"
        summary_message += f"- Age: {patient['age']} years\n"
        summary_message += f"- Gender: {patient['gender']}\n"
        summary_message += f"- Chest Pain: {patient['chest_pain']}\n"
        summary_message += f"- Resting Blood Pressure: {patient['resting_bp']} mmHg\n"
        summary_message += f"- Cholesterol: {patient['cholesterol']} mg/dL\n"
        summary_message += f"- Max Heart Rate: {patient['max_hr']} bpm\n"
        summary_message += f"- ST Depression (Oldpeak): {patient['oldpeak']}\n"
        summary_message += f"- Slope: {patient['slope']}\n"
        summary_message += f"- Vessels: {patient['vessels']}\n"
        summary_message += "Recommendation: Continue regular health check-ups, monitor blood pressure and cholesterol levels."

    return summary_message


@app.route('/consult_request', methods=['POST'])
def consult_request():
    # Check if the user is logged in
    if 'user' not in session:
        return redirect(url_for('home'))

    # Get patient details from session
    patient_id = session['user']

    # Read patient data from CSV or initialize an empty DataFrame
    if os.path.exists(PATIENTS_CSV):
        df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
    else:
        return "Error: Patient data not found."

    # Check if the patient exists in the dataset
    if df_patients.empty or patient_id not in df_patients['patient_id'].values:
        return "Error: Patient not found."

    patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

    # Read heart disease report data from CSV or initialize an empty DataFrame
    if os.path.exists(HEART_DISEASE_CSV):
        df_heart = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
    else:
        return "Error: Heart disease report data not found."

    # Check if any heart disease report exists
    if df_heart.empty:
        return "Error: No heart disease report found."

    # Get the patient's heart disease report
    patient_data = df_heart[df_heart['patient_id'] == patient_id]
    if patient_data.empty:
        return "Error: No heart disease report found for this patient."

    latest_report = patient_data.iloc[-1]

    # Initialize Patient Active CSV if it doesn't exist
    if os.path.exists(PATIENT_ACTIVE_CSV):
        df_active = pd.read_csv(PATIENT_ACTIVE_CSV, dtype=str)
    else:
        # Create an empty DataFrame with the correct columns if the file doesn't exist
        df_active = pd.DataFrame(
            columns=['patient_id', 'name', 'age', 'gender', 'message', 'result'])

    # Check if the patient already exists in active patients
    if patient_id in df_active['patient_id'].values:
        # Update existing entry with new consultation request
        df_active.loc[df_active['patient_id'] == patient_id,
                      'message'] = 'Requesting Consultation from Doctor'

    else:
        # Create a new entry for the active patient consultation request
        new_entry = pd.DataFrame([{
            'patient_id': patient_id,
            'name': patient['name'],
            'age': patient['age'],
            'email': patient['email'],
            'gender': patient['gender'],
            'message': 'Requesting Consultation from Doctor',
            'result': latest_report['result'],
        }])
        # Append the new entry to the active patients' DataFrame
        df_active = pd.concat([df_active, new_entry], ignore_index=True)

    # Remove duplicate patient entries, keep the last one in case of multiple requests
    df_active.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)

    # Save the updated data back to the CSV
    df_active.to_csv(PATIENT_ACTIVE_CSV, index=False)

    # Redirect to a success page after the request is processed
    return redirect(url_for('success_page'))


# @app.route('/consult_request', methods=['POST'])
# def consult_request():
#     # Check if the user is logged in
#     if 'user' not in session:
#         return redirect(url_for('home'))

#     # Get patient details from session
#     patient_id = session['user']

#     # Read patient data from CSV or initialize an empty DataFrame
#     if os.path.exists(PATIENTS_CSV):
#         df_patients = pd.read_csv(PATIENTS_CSV, dtype=str)
#     else:
#         return "Error: Patient data not found."

#     # Check if the patient exists in the dataset
#     if df_patients.empty or patient_id not in df_patients['patient_id'].values:
#         return "Error: Patient not found."

#     patient = df_patients[df_patients['patient_id'] == patient_id].iloc[0]

#     # Read heart disease report data from CSV or initialize an empty DataFrame
#     if os.path.exists(HEART_DISEASE_CSV):
#         df_heart = pd.read_csv(HEART_DISEASE_CSV, dtype=str)
#     else:
#         return "Error: Heart disease report data not found."

#     # Check if any heart disease report exists
#     if df_heart.empty:
#         return "Error: No heart disease report found."

#     # Get the patient's heart disease report
#     patient_data = df_heart[df_heart['patient_id'] == patient_id]
#     if patient_data.empty:
#         return "Error: No heart disease report found for this patient."

#     latest_report = patient_data.iloc[-1]

#     # Create a more readable and structured report summary
#     report_summary = f"""
#     <strong>Diagnosis:</strong> {'Positive' if latest_report['result'] == '1' else 'Negative'}<br>
#     <strong>Blood Pressure:</strong> {latest_report['resting_bp']} mmHg<br>
#     <strong>Cholesterol:</strong> {latest_report['cholesterol']} mg/dL<br>
#     <strong>Max Heart Rate:</strong> {latest_report['max_hr']} bpm<br>
#     <strong>ST Depression (Oldpeak):</strong> {latest_report['oldpeak']}<br>
#     <strong>Resting Electrocardiographic Result:</strong> {latest_report['rest_ecg']}<br>
#     <strong>Exercise Induced Angina:</strong> {latest_report['exercise_angina']}<br>
#     <strong>Slope of the Peak Exercise ST Segment:</strong> {latest_report['slope']}<br>
#     <strong>Vessels Colored by Fluoroscopy:</strong> {latest_report['vessels']}<br>
#     """

#     # Store the request in the active patients CSV
#     if os.path.exists(PATIENT_ACTIVE_CSV):
#         df_active = pd.read_csv(PATIENT_ACTIVE_CSV, dtype=str)
#     else:
#         df_active = pd.DataFrame(columns=['patient_id', 'name', 'age', 'gender', 'message', 'result', 'report_summary'])

#     # Create a new entry for the active patient consultation request
#     new_entry = pd.DataFrame([{
#         'patient_id': patient_id,
#         'name': patient['name'],
#         'age': patient['age'],
#         'gender': patient['gender'],
#         'message': 'Requesting Consultation from Doctor',
#         'result': latest_report['result'],
#         'report_summary': report_summary
#     }])

#     # Append the new entry to the active patients' CSV and ensure no duplicates
#     df_active = pd.concat([df_active, new_entry], ignore_index=True)
#     df_active.drop_duplicates(subset=['patient_id'], keep='last', inplace=True)
#     df_active.to_csv(PATIENT_ACTIVE_CSV, index=False)

#     # Redirect to a success page after the request is processed
#     return redirect(url_for('success_page'))


# # Ensure CSV files exist
# if not os.path.exists(PATIENT_CONSULTANT_CSV):
#     pd.DataFrame(columns=['patient_id', 'message']).to_csv(PATIENT_CONSULTANT_CSV, index=False)

# if not os.path.exists(DOCTOR_CONSULTANT_CSV):
#     pd.DataFrame(columns=['patient_id', 'doctor_reply']).to_csv(DOCTOR_CONSULTANT_CSV, index=False)


@app.route('/patient_chat', methods=['GET', 'POST'])
def patient_chat():
    if 'user' not in session:
        return redirect(url_for('home'))

    patient_id = session['user']

    # Read messages from the consultation CSV or create a new DataFrame if it doesn't exist
    if os.path.exists(FINAL_CONSULT_CSV):
        try:
            df_consult = pd.read_csv(FINAL_CONSULT_CSV, dtype=str)
        except pd.errors.EmptyDataError:
            df_consult = pd.DataFrame(columns=[
                                      'patient_id', 'patient_name', 'doctor_id', 'message', 'sender', 'timestamp'])
    else:
        df_consult = pd.DataFrame(columns=[
                                  'patient_id', 'patient_name', 'doctor_id', 'message', 'sender', 'timestamp'])

    # Filter messages for the logged-in patient
    patient_messages = df_consult[df_consult['patient_id'] ==
                                  patient_id] if not df_consult.empty else pd.DataFrame()

    if request.method == 'POST':
        message = request.form.get('message')
        if message:
            new_message = pd.DataFrame([{
                'patient_id': patient_id,
                'patient_name': session.get('name', 'Unknown'),
                'doctor_id': 'Pending',
                'message': message,
                'sender': 'Patient',
                'timestamp': pd.Timestamp.now()
            }])

            # Append the new message to the existing consultation data
            df_consult = pd.concat(
                [df_consult, new_message], ignore_index=True)

            # Write the updated DataFrame back to the CSV
            df_consult.to_csv(FINAL_CONSULT_CSV, index=False)

        return redirect(url_for('patient_chat'))

    # Render the chat page with the filtered patient messages
    return render_template('patient_consult.html', messages=patient_messages.to_dict(orient='records'))


# @app.route('/doctor_chat/<patient_id>', methods=['GET', 'POST'])
# def doctor_chat(patient_id):
#     # Check if the doctor is logged in
#     if 'user' not in session:
#         return redirect(url_for('home'))  # Redirect to the home page if not logged in

#     # Read the consultation CSV file if it exists
#     if os.path.exists(FINAL_CONSULT_CSV):
#         try:
#             df_consult = pd.read_csv(FINAL_CONSULT_CSV, dtype=str)
#         except pd.errors.EmptyDataError:
#             df_consult = pd.DataFrame(columns=['patient_id', 'patient_name', 'doctor_id', 'message', 'sender', 'timestamp'])
#     else:
#         df_consult = pd.DataFrame(columns=['patient_id', 'patient_name', 'doctor_id', 'message', 'sender', 'timestamp'])

#     # Filter messages for the selected patient
#     doctor_messages = df_consult[df_consult['patient_id'] == patient_id] if not df_consult.empty else pd.DataFrame()

#     if request.method == 'POST':
#         # Get the message from the form
#         message = request.form.get('message')
#         if message:
#             # Get patient name from the consultation data or default to "Unknown"
#             patient_name = df_consult[df_consult['patient_id'] == patient_id]['patient_name'].iloc[0] if not df_consult[df_consult['patient_id'] == patient_id].empty else "Unknown"

#             # Create a new message entry
#             new_message = pd.DataFrame([{
#                 'patient_id': patient_id,
#                 'patient_name': patient_name,
#                 'doctor_id': session['user'],
#                 'message': message,
#                 'sender': 'Doctor',
#                 'timestamp': pd.Timestamp.now()
#             }])

#             # Append the new message to the existing consultation data
#             df_consult = pd.concat([df_consult, new_message], ignore_index=True)

#             # Write the updated DataFrame back to the CSV
#             df_consult.to_csv(FINAL_CONSULT_CSV, index=False)

#         # After posting, redirect to the same page to refresh the messages
#         return redirect(url_for('doctor_chat', patient_id=patient_id))

#     # Render the chat page with the filtered doctor messages
#     return render_template('doctor_chat.html', messages=doctor_messages.to_dict(orient='records'), patient_id=patient_id)


@app.route('/doctor_chat/<patient_id>', methods=['GET', 'POST'])
def doctor_chat(patient_id):
    # Check if the doctor is logged in
    if 'user' not in session:
        # Redirect to the home page if not logged in
        return redirect(url_for('home'))

    # Read the consultation CSV file if it exists
    if os.path.exists(FINAL_CONSULT_CSV):
        try:
            df_consult = pd.read_csv(FINAL_CONSULT_CSV, dtype=str)
        except pd.errors.EmptyDataError:
            df_consult = pd.DataFrame(columns=[
                                      'patient_id', 'patient_name', 'doctor_id', 'message', 'sender', 'timestamp'])
    else:
        df_consult = pd.DataFrame(columns=[
                                  'patient_id', 'patient_name', 'doctor_id', 'message', 'sender', 'timestamp'])

    # Filter messages for the selected patient
    doctor_messages = df_consult[df_consult['patient_id'] ==
                                 patient_id] if not df_consult.empty else pd.DataFrame()

    if request.method == 'POST':
        # Get the message from the form
        message = request.form.get('message')
        if message:
            # Get patient name from the consultation data or default to "Unknown"
            patient_name = df_consult[df_consult['patient_id'] == patient_id]['patient_name'].iloc[
                0] if not df_consult[df_consult['patient_id'] == patient_id].empty else "Unknown"

            # Create a new message entry
            new_message = pd.DataFrame([{
                'patient_id': patient_id,
                'patient_name': patient_name,
                'doctor_id': session['user'],
                'message': message,
                'sender': 'Doctor',
                'timestamp': pd.Timestamp.now()
            }])

            # Append the new message to the existing consultation data
            df_consult = pd.concat(
                [df_consult, new_message], ignore_index=True)

            # Write the updated DataFrame back to the CSV
            df_consult.to_csv(FINAL_CONSULT_CSV, index=False)

        # After posting, redirect to the same page to refresh the messages
        return redirect(url_for('doctor_chat', patient_id=patient_id))

    # Render the chat page with the filtered doctor messages
    return render_template('doctor_chat.html', messages=doctor_messages.to_dict(orient='records'), patient_id=patient_id)


@app.route('/delete_patient/<patient_id>')
def delete_patient(patient_id):
    if 'doctor' not in session:
        return redirect(url_for('home'))

    try:
        df = pd.read_csv(PATIENT_ACTIVE_CSV, dtype=str)
        df = df[df['patient_id'] != patient_id]  # Remove patient entry
        df.to_csv(PATIENT_ACTIVE_CSV, index=False)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass

    return redirect(url_for('doctor_dashboard'))


# Route for Success Page
@app.route('/successpage')
def success_page():
    return render_template('successpage.html')


# Logout
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))


if __name__ == '__main__':
    app.run(debug=True)
