import pandas as pd
import numpy as np
import os

def load_data(filepath):
    """Load dataset from csv file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    return pd.read_csv(filepath)

def preprocess_data(df, is_train=True):
    """
    Perform preprocessing steps:
    1. Impute missing values
    2. Encode categorical columns
    3. Scale numerical features
    """
    df_clean = df.copy()
    
    # Remove Loan_ID as it is not a feature
    if 'Loan_ID' in df_clean.columns:
        df_clean = df_clean.drop(columns=['Loan_ID'])
        
    # Define categorical and numerical columns
    categorical_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    numerical_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    
    # 1. Imputation
    # Categorical: fill with mode
    for col in categorical_cols:
        if col in df_clean.columns:
            mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
            df_clean[col] = df_clean[col].fillna(mode_val)
            
    # Numerical: fill with median (except Credit_History which is binary, fill with mode)
    if 'Credit_History' in df_clean.columns:
        ch_mode = df_clean['Credit_History'].mode()[0] if not df_clean['Credit_History'].mode().empty else 1.0
        df_clean['Credit_History'] = df_clean['Credit_History'].fillna(ch_mode)
        
    for col in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']:
        if col in df_clean.columns:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            
    # 2. Encoding categorical variables
    # Binary variables
    binary_mapping = {
        'Gender': {'Male': 1, 'Female': 0},
        'Married': {'Yes': 1, 'No': 0},
        'Education': {'Graduate': 1, 'Not Graduate': 0},
        'Self_Employed': {'Yes': 1, 'No': 0}
    }
    
    for col, mapping in binary_mapping.items():
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].map(mapping).fillna(0).astype(int)
            
    # Ordinal/Label encoding for Dependents and Property_Area
    if 'Dependents' in df_clean.columns:
        dep_mapping = {'0': 0, '1': 1, '2': 2, '3+': 3}
        df_clean['Dependents'] = df_clean['Dependents'].map(dep_mapping).fillna(0).astype(int)
        
    if 'Property_Area' in df_clean.columns:
        prop_mapping = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}
        df_clean['Property_Area'] = df_clean['Property_Area'].map(prop_mapping).fillna(0).astype(int)
        
    # Encode Target (Loan_Status) if it exists
    if 'Loan_Status' in df_clean.columns:
        df_clean['Loan_Status'] = df_clean['Loan_Status'].map({'Y': 1, 'N': 0}).fillna(0).astype(int)
        
    # 3. Scaling numerical features (Min-Max Scaling to [0, 1] for simplicity and robustness)
    num_to_scale = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']
    for col in num_to_scale:
        if col in df_clean.columns:
            min_val = df_clean[col].min()
            max_val = df_clean[col].max()
            if max_val - min_val > 0:
                df_clean[col] = (df_clean[col] - min_val) / (max_val - min_val)
            else:
                df_clean[col] = 0.0
                
    return df_clean

def save_preprocessed_data(df, output_path):
    """Save processed dataframe to a csv file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Preprocessed dataset saved to {output_path}")

if __name__ == "__main__":
    # Standard paths
    base_dir = r"C:\Users\HP\.gemini\antigravity\scratch\SMSML_Vanensia-Mbiliyora"
    raw_path = os.path.join(base_dir, "Eksperimen_SML_Vanensia-Mbiliyora", "namadataset_raw", "loan_raw.csv")
    output_path = os.path.join(base_dir, "Eksperimen_SML_Vanensia-Mbiliyora", "preprocessing", "namadataset_preprocessing", "loan_preprocessing.csv")
    
    print("Starting automated preprocessing...")
    try:
        raw_df = load_data(raw_path)
        clean_df = preprocess_data(raw_df)
        save_preprocessed_data(clean_df, output_path)
        print("Preprocessing successfully completed!")
    except Exception as e:
        print(f"Error during preprocessing: {e}")
