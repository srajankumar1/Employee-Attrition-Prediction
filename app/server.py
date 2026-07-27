import os
import json
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request

app = Flask(__name__, template_folder="templates", static_folder="static")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_FILE = os.path.join(BASE_DIR, "data", "results.json")
MODEL_FILE = os.path.join(BASE_DIR, "data", "model_artifacts.pkl")

results_cache = None
model_artifacts = None

def load_data_artifacts():
    global results_cache, model_artifacts
    if results_cache is None and os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r") as f:
            results_cache = json.load(f)
            
    if model_artifacts is None and os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, "rb") as f:
            model_artifacts = pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/results')
def get_results():
    load_data_artifacts()
    if results_cache is None:
        # Fallback if results haven't been computed yet
        from src.train_and_evaluate import run_full_pipeline
        res = run_full_pipeline()
        return jsonify(res)
    return jsonify(results_cache)

@app.route('/api/predict', methods=['POST'])
def predict():
    load_data_artifacts()
    
    if model_artifacts is None:
        return jsonify({'error': 'Model artifacts not found'}), 500
        
    data = request.json or {}
    
    model = model_artifacts['model']
    scaler = model_artifacts['scaler']
    feature_names = model_artifacts['feature_names']
    X_df_template = model_artifacts['X_df']
    
    # Construct input row using defaults from template where missing
    input_dict = {}
    for col in X_df_template.columns:
        default_val = X_df_template[col].iloc[0]
        if isinstance(default_val, (int, float, np.integer, np.floating)):
            input_dict[col] = float(data.get(col, X_df_template[col].median()))
        else:
            input_dict[col] = str(data.get(col, default_val))
            
    input_df = pd.DataFrame([input_dict])
    
    # One-Hot Encoding matching trained feature columns
    categorical_cols = model_artifacts['categorical_cols']
    input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
    
    # Reindex to match original feature columns
    input_encoded = input_encoded.reindex(columns=feature_names, fill_value=0)
    
    # Scale features
    X_scaled = scaler.transform(input_encoded)
    
    # Probability prediction
    prob_attrition = float(model.predict_proba(X_scaled)[0, 1])
    prob_pct = round(prob_attrition * 100, 1)
    
    # Determine risk tier
    if prob_pct >= 60.0:
        risk_level = 'High'
        risk_color = '#ef4444'
    elif prob_pct >= 30.0:
        risk_level = 'Medium'
        risk_color = '#f59e0b'
    else:
        risk_level = 'Low'
        risk_color = '#10b981'
        
    # Key risk drivers analysis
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
        
    # Recommendations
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

# Always ensure data artifacts exist when server starts
load_data_artifacts()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    print(f"Starting Employee Attrition Server on port {port}")
    app.run(host='0.0.0.0', port=port, debug=False)
