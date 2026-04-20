from flask import Flask, render_template, request 
import joblib
import numpy as np 
import pandas as pd 
import os  

app = Flask(__name__)

MODEL_PATH = r'C:\Users\USER\Downloads\Final year project\ckd_prediction\models\best_ckd_model.pkl'
SCALER_PATH = r'C:\Users\USER\Downloads\Final year project\ckd_prediction\models\scaler.pkl'

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")  
    model = None
    scaler = None

ALL_FEATURES = ['age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 
                'ba', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 
                'wbcc', 'rbcc', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']

NUMERICAL_FEATURES = ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 
                      'sod', 'pot', 'hemo', 'pcv', 'wbcc', 'rbcc']

DEFAULTS = {
    'su': 0,
    'pc': 1,
    'pcc': 0,
    'ba': 0,
    'sod': 135.0,
    'pot': 4.5,
    'wbcc': 8000,
    'rbcc': 4.7,
    'htn': 0,
    'dm': 0,
    'cad': 0,
    'appet': 1,
    'pe': 0,
    'ane': 0
}

FEATURE_IMPORTANCE = {
    'sc': 0.25, 'hemo': 0.20, 'sg': 0.15, 'al': 0.12, 'bp': 0.10,
    'age': 0.08, 'bgr': 0.05, 'bu': 0.03, 'rbc': 0.01, 'pcv': 0.01
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_form')
def predict_form():
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "Error: Model not loaded", 500
    
    try:
        input_data = {
            'age':  float(request.form['age']),
            'bp':   float(request.form['bp']),
            'sg':   float(request.form['sg']),
            'al':   float(request.form['al']),
            'bgr':  float(request.form['bgr']),
            'bu':   float(request.form['bu']),
            'sc':   float(request.form['sc']),
            'hemo': float(request.form['hemo']),
            'pcv':  float(request.form['pcv']),
            'rbc':  int(request.form['rbc'])
        }

        feature_values = []
        for feature in ALL_FEATURES:
            if feature in input_data:
                feature_values.append(input_data[feature])
            else:
                feature_values.append(DEFAULTS[feature])

        feature_df = pd.DataFrame([feature_values], columns=ALL_FEATURES)

        # Debug prints - inside try block with correct indentation
        print("\n--- RAW INPUT FROM FORM ---")
        print(input_data)

        print("\n--- FULL FEATURE ARRAY BEFORE SCALING ---")
        for col, val in zip(ALL_FEATURES, feature_values):
            print(f"  {col}: {val}")

        feature_df[NUMERICAL_FEATURES] = scaler.transform(feature_df[NUMERICAL_FEATURES])

        print("\n--- AFTER SCALING ---")
        print(feature_df[ALL_FEATURES].values)

        prediction = model.predict(feature_df[ALL_FEATURES])[0]
        prediction_proba = model.predict_proba(feature_df[ALL_FEATURES])[0]
        confidence = prediction_proba[prediction] * 100

        print(f"\n--- PREDICTION: {prediction} | CONFIDENCE: {confidence:.2f}% ---\n")

        if prediction == 1:
            risk_level = "High Risk"
            risk_class = "danger"
            message = "CKD detected. Clinical evaluation recommended."
        else:
            risk_level = "Low Risk"
            risk_class = "success"
            message = "No CKD detected. Continue regular monitoring."

        return render_template('result.html',
                               prediction=prediction,
                               risk_level=risk_level,
                               risk_class=risk_class,
                               confidence=round(confidence, 2),
                               message=message,
                               input_data=input_data,
                               feature_importance=FEATURE_IMPORTANCE)
    
    except KeyError as e:
        return f"Missing form field: {str(e)}", 400
    except Exception as e:
        return f"Error during prediction: {str(e)}", 500

if __name__ == '__main__':
    print("CKD Prediction System")
    print("Running on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)