import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if os.path.join(BASE_DIR, "src") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "src"))

app = Flask(__name__, template_folder="templates", static_folder="static")

RESULTS_FILE = os.path.join(BASE_DIR, "data", "results.json")
MODEL_FILE = os.path.join(BASE_DIR, "data", "model_artifacts.pkl")

results_cache = None
model_artifacts = None

def load_data_artifacts():
    global results_cache, model_artifacts
    
    # Load JSON results
    if results_cache is None:
        if os.path.exists(RESULTS_FILE):
            try:
                with open(RESULTS_FILE, "r") as f:
                    results_cache = json.load(f)
            except Exception as e:
                print("Failed to load results.json:", e)
                
    # Load Model artifacts
    if model_artifacts is None:
        if os.path.exists(MODEL_FILE):
            try:
                with open(MODEL_FILE, "rb") as f:
                    model_artifacts = pickle.load(f)
            except Exception as e:
                print("Failed to unpickle model_artifacts.pkl, regenerating...", e)
                model_artifacts = None

    # If missing, regenerate on the fly
    if results_cache is None or model_artifacts is None:
        try:
            print("Regenerating full model pipeline on server startup...")
            from src.train_and_evaluate import run_full_pipeline
            results_cache = run_full_pipeline()
            with open(MODEL_FILE, "rb") as f:
                model_artifacts = pickle.load(f)
        except Exception as err:
            print("Pipeline regeneration error:", err)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/results')
def get_results():
    load_data_artifacts()
    return jsonify(results_cache or {})

@app.route('/api/predict', methods=['POST'])
def predict():
    load_data_artifacts()
    
    if model_artifacts is None:
        return jsonify({'error': 'Model artifacts not available'}), 500
        
    data = request.json or {}
    
    model = model_artifacts['model']
    scaler = model_artifacts['scaler']
    feature_names = model_artifacts['feature_names']
    categorical_cols = model_artifacts['categorical_cols']
    column_defaults = model_artifacts.get('column_defaults', {})
    
    # Construct input row
    input_dict = {}
    for col, default_val in column_defaults.items():
        if isinstance(default_val, (int, float, np.integer, np.floating)):
            input_dict[col] = float(data.get(col, default_val))
        else:
            input_dict[col] = str(data.get(col, default_val))
            
    input_df = pd.DataFrame([input_dict])
    
    # One-Hot Encoding
    input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
    input_encoded = input_encoded.reindex(columns=feature_names, fill_value=0)
    
    # Scale & Predict
    X_scaled = scaler.transform(input_encoded)
    prob_attrition = float(model.predict_proba(X_scaled)[0, 1])
    prob_pct = round(prob_attrition * 100, 1)
    
    if prob_pct >= 60.0:
        risk_level = 'High'
        risk_color = '#ef4444'
    elif prob_pct >= 30.0:
        risk_level = 'Medium'
        risk_color = '#f59e0b'
    else:
        risk_level = 'Low'
        risk_color = '#10b981'
        
    risk_drivers = []
    overtime_val = str(data.get('OverTime', 'No')).strip().lower()
    if overtime_val == 'yes':
        risk_drivers.append({'factor': 'Working Overtime', 'impact': '+25% Risk Increase', 'type': 'high'})
        
    stock_opt = float(data.get('StockOptionLevel', 0))
    if stock_opt == 0:
        risk_drivers.append({'factor': 'Zero Stock Options (Level 0)', 'impact': '+18% Risk Increase', 'type': 'high'})
        
    marital = str(data.get('MaritalStatus', 'Single')).strip().lower()
    if marital == 'single':
        risk_drivers.append({'factor': 'Single Marital Status', 'impact': '+12% Risk Increase', 'type': 'medium'})
        
    monthly_inc = float(data.get('MonthlyIncome', 5000))
    if monthly_inc < 3500:
        risk_drivers.append({'factor': 'Low Monthly Compensation', 'impact': '+15% Risk Increase', 'type': 'high'})
        
    work_life = float(data.get('WorkLifeBalance', 3))
    if work_life <= 2:
        risk_drivers.append({'factor': 'Poor Work-Life Balance Rating', 'impact': '+14% Risk Increase', 'type': 'high'})
        
    if not risk_drivers:
        risk_drivers.append({'factor': 'Standard Work Profile', 'impact': 'Low Volatility', 'type': 'low'})
        
    recommendations = []
    if overtime_val == 'yes':
        recommendations.append("Rebalance workload to eliminate mandatory overtime and prevent burnout.")
    if stock_opt == 0:
        recommendations.append("Consider awarding equity/stock options to increase long-term retention alignment.")
    if monthly_inc < 4000:
        recommendations.append("Perform compensation benchmark review for competitive salary adjustment.")
    if work_life <= 2:
        recommendations.append("Offer flexible working hours or remote work options to improve work-life satisfaction.")
    if not recommendations:
        recommendations.append("Maintain regular 1-on-1 check-ins and career progression discussions.")
        
    return jsonify({
        'probability_percent': prob_pct,
        'risk_level': risk_level,
        'risk_color': risk_color,
        'risk_drivers': risk_drivers,
        'recommendations': recommendations
    })

# Load artifacts on module import
try:
    load_data_artifacts()
except Exception as e:
    print("Startup load_data_artifacts warning:", e)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port, debug=False)
