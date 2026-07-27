import os
import json
import copy
import pickle
import numpy as np
import pandas as pd

from data_loader import get_or_download_dataset, preprocess_data
from dataset_generator import generate_ibm_hr_dataset
from eda_stats import run_chi_square_tests
from sampling import get_stratified_kfold_splits, get_bootstrap_splits, get_smote_kfold_splits
from model_trainer import get_models, evaluate_model_on_splits
from statistical_tests import run_shapiro_wilk_tests, run_paired_ttests

def run_full_pipeline():
    print("=== Step 1: Loading Dataset ===")
    csv_path = "data/ibm_hr_attrition.csv"
    if not os.path.exists(csv_path):
        generate_ibm_hr_dataset(csv_path)
    
    df = get_or_download_dataset()
    data = preprocess_data(df)
    
    X_scaled = data['X_scaled']
    y = data['y']
    feature_names = data['feature_names']
    df_clean = data['df_clean']
    
    print("=== Step 2: Chi-Square Independence Tests ===")
    chi2_results = run_chi_square_tests(df_clean)
    
    print("=== Step 3: Running ML Models across 3 Sampling Strategies ===")
    models = get_models()
    
    strategies = {
        'Stratified K-Fold (k=10)': get_stratified_kfold_splits(X_scaled, y, n_splits=10),
        'Bootstrap Sampling (10 iterations)': get_bootstrap_splits(X_scaled, y, n_iterations=10),
        'SMOTE + K-Fold (Balanced)': get_smote_kfold_splits(X_scaled, y, n_splits=10)
    }
    
    pipeline_output = {
        'summary': {
            'total_employees': len(df_clean),
            'attrition_count': int(sum(y)),
            'no_attrition_count': int(len(y) - sum(y)),
            'attrition_rate_pct': float(round(sum(y) / len(y) * 100, 2)),
            'num_features': len(feature_names)
        },
        'chi2_results': chi2_results,
        'strategies': {}
    }
    
    for strat_name, splits in strategies.items():
        print(f"\n--> Running Strategy: {strat_name}")
        strat_model_evals = []
        
        for m_name, m_inst in models.items():
            eval_res = evaluate_model_on_splits(m_name, m_inst, splits)
            strat_model_evals.append(eval_res)
            print(f"    [{m_name:<20}] Mean Acc: {eval_res['mean_accuracy']:.4f} ± {eval_res['std_accuracy']:.4f} | F1: {eval_res['mean_f1']:.4f} | ROC-AUC: {eval_res['mean_roc']:.4f}")
            
        shapiro_res = run_shapiro_wilk_tests(strat_model_evals)
        paired_t_res = run_paired_ttests(strat_model_evals)
        
        pipeline_output['strategies'][strat_name] = {
            'models': strat_model_evals,
            'shapiro_wilk': shapiro_res,
            'paired_ttests': paired_t_res
        }
        
    print("\n=== Step 4: Training Final Production Model ===")
    from sklearn.ensemble import RandomForestClassifier
    rf_prod = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf_prod.fit(X_scaled, y)
    
    importances = rf_prod.feature_importances_
    sorted_feat_idx = np.argsort(importances)[::-1]
    top_features = []
    for idx in sorted_feat_idx[:15]:
        top_features.append({
            'feature': feature_names[idx],
            'importance': float(round(importances[idx], 4))
        })
    pipeline_output['top_feature_importances'] = top_features
    
    os.makedirs("data", exist_ok=True)
    with open("data/results.json", "w") as f:
        json.dump(pipeline_output, f, indent=2)
    print("Saved pipeline execution statistics to data/results.json")
    
    # Store standard primitives to guarantee 100% pickle compatibility
    column_defaults = {}
    for col in data['X_df'].columns:
        val = data['X_df'][col].iloc[0]
        if isinstance(val, (int, float, np.integer, np.floating)):
            column_defaults[col] = float(data['X_df'][col].median())
        else:
            column_defaults[col] = str(val)
            
    artifacts = {
        'model': rf_prod,
        'scaler': data['scaler'],
        'feature_names': list(feature_names),
        'categorical_cols': list(data['categorical_cols']),
        'column_defaults': column_defaults
    }
    with open("data/model_artifacts.pkl", "wb") as f:
        pickle.dump(artifacts, f)
    print("Saved clean production model artifacts to data/model_artifacts.pkl")
    
    return pipeline_output

if __name__ == "__main__":
    run_full_pipeline()
