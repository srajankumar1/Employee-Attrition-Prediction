import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

DATA_URL = "https://raw.githubusercontent.com/ibm-developer-skills-network/resources/main/WA_Fn-UseC_-HR-Employee-Attrition.csv"

def get_or_download_dataset(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "ibm_hr_attrition.csv")
    
    if not os.path.exists(csv_path):
        print(f"Downloading IBM HR dataset from {DATA_URL}...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(csv_path, index=False)
        print(f"Saved dataset to {csv_path}")
    else:
        df = pd.read_csv(csv_path)
    
    return df

def preprocess_data(df):
    """
    Cleans and encodes IBM HR Attrition dataset.
    Returns:
      df_clean: DataFrame with original column names (and Attrition encoded 0/1)
      X_scaled: Normalized feature matrix
      y: Binary target array (0 = No Attrition, 1 = Yes Attrition)
      feature_names: List of X column names
      encoders: Dict of label encoders for categorical columns
      scaler: Fitted StandardScaler instance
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
    categorical_cols = df_clean.select_dtypes(include=['object', 'category']).columns.tolist()
    if 'Attrition' in categorical_cols:
        categorical_cols.remove('Attrition')
        
    encoders = {}
    X_df = df_clean.drop(columns=['Attrition', 'Attrition_Binary']).copy()
    
    # One-Hot Encoding for categorical features for ML, keep mapping for reference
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
