import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://raw.githubusercontent.com/ibm-developer-skills-network/resources/main/WA_Fn-UseC_-HR-Employee-Attrition.csv"

def get_or_download_dataset(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "ibm_hr_attrition.csv")
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        from dataset_generator import generate_ibm_hr_dataset
        df = generate_ibm_hr_dataset(csv_path)
        
    return df

def preprocess_data(df):
    """
    Cleans and encodes IBM HR Attrition dataset cleanly across all pandas versions.
    """
    df_clean = df.copy()
    
    # Drop zero variance / uninformative columns
    uninformative_cols = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']
    for col in uninformative_cols:
        if col in df_clean.columns:
            df_clean = df_clean.drop(columns=[col])
            
    # Binary Target mapping
    y = (df_clean['Attrition'].astype(str).str.strip().str.lower() == 'yes').astype(int).values
    df_clean['Attrition_Binary'] = y
    
    # Categorical columns
    categorical_cols = [
        col for col in df_clean.columns 
        if col not in ['Attrition', 'Attrition_Binary'] and (
            df_clean[col].dtype == 'object' or 
            isinstance(df_clean[col].dtype, pd.CategoricalDtype) or
            str(df_clean[col].dtype).startswith('string')
        )
    ]
        
    X_df = df_clean.drop(columns=['Attrition', 'Attrition_Binary']).copy()
    
    # One-Hot Encoding for categorical features for ML
    X_encoded = pd.get_dummies(X_df, columns=categorical_cols, drop_first=True)
    feature_names = X_encoded.columns.tolist()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    
    return {
        'df_raw': df,
        'df_clean': df_clean,
        'X_df': X_df,
        'X_encoded': X_encoded,
        'X_scaled': X_scaled,
        'y': y,
        'feature_names': feature_names,
        'scaler': scaler,
        'categorical_cols': categorical_cols
    }

if __name__ == "__main__":
    df = get_or_download_dataset()
    data_dict = preprocess_data(df)
    print(f"Dataset shape: {data_dict['df_clean'].shape}, Features: {len(data_dict['feature_names'])}, Target balance: {np.bincount(data_dict['y'])}")
