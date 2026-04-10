"""
Utility functions for the Employment Matcher System.
Handles data preprocessing, encoding, and prediction utilities.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# Define the feature columns used for training and prediction
FEATURE_COLUMNS = [
    'skills', 'job_type', 'experience_level', 'accessibility_needs',
    'education_level', 'preferred_work_mode', 'location_flexibility',
    'language_proficiency', 'job_category'
]

TARGET_COLUMN = 'match_result'

# Define valid values for each feature (used for validation and encoding)
VALID_VALUES = {
    'skills': [
        'data_entry', 'programming', 'customer_service', 'graphic_design',
        'accounting', 'data_analysis', 'writing', 'reception', 'teaching', 'sales'
    ],
    'job_type': ['clerical', 'technical', 'service', 'creative'],
    'experience_level': ['entry', 'mid', 'senior'],
    'accessibility_needs': [
        'wheelchair_accessible', 'screen_reader', 'hearing_aid',
        'visual_impairment', 'none'
    ],
    'education_level': ['high_school', 'bachelors', 'masters'],
    'preferred_work_mode': ['remote', 'onsite', 'hybrid'],
    'location_flexibility': ['flexible', 'fixed'],
    'language_proficiency': ['english'],
    'job_category': [
        'administration', 'software_development', 'retail', 'design',
        'finance', 'content_creation', 'education'
    ]
}

# Global label encoders dictionary
_label_encoders = {}


def get_label_encoders():
    """Get or initialize label encoders for all categorical features."""
    global _label_encoders
    if not _label_encoders:
        for col in FEATURE_COLUMNS:
            le = LabelEncoder()
            le.fit(VALID_VALUES[col])
            _label_encoders[col] = le
    return _label_encoders


def load_data(data_path):
    """
    Load and validate the dataset from CSV.
    
    Args:
        data_path (str): Path to the CSV file.
    
    Returns:
        pd.DataFrame: Loaded dataframe.
    """
    df = pd.read_csv(data_path)
    
    # Validate required columns exist
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    print(f"✅ Dataset loaded successfully: {df.shape[0]} records, {df.shape[1]} columns")
    return df


def preprocess_data(df, fit=True):
    """
    Preprocess the dataframe by encoding categorical features.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        fit (bool): Whether to fit the encoders (True for training, False for prediction).
    
    Returns:
        tuple: (X, y) where X is the encoded feature matrix and y is the encoded target.
    """
    encoders = get_label_encoders()
    df_encoded = df.copy()
    
    # Encode feature columns
    for col in FEATURE_COLUMNS:
        if col in df_encoded.columns:
            df_encoded[col] = encoders[col].transform(df_encoded[col])
    
    X = df_encoded[FEATURE_COLUMNS].values
    
    # Encode target if present
    y = None
    if TARGET_COLUMN in df_encoded.columns:
        target_encoder = LabelEncoder()
        target_encoder.fit(['Good', 'Medium', 'Poor'])
        y = target_encoder.transform(df_encoded[TARGET_COLUMN])
    
    return X, y


def preprocess_input(input_data):
    """
    Preprocess a single input dictionary for prediction.
    
    Args:
        input_data (dict): Dictionary with feature names as keys.
    
    Returns:
        np.ndarray: Encoded feature array ready for prediction.
    """
    encoders = get_label_encoders()
    encoded_values = []
    
    for col in FEATURE_COLUMNS:
        value = input_data.get(col, '')
        if value not in VALID_VALUES[col]:
            raise ValueError(
                f"Invalid value '{value}' for '{col}'. "
                f"Valid values: {VALID_VALUES[col]}"
            )
        encoded_val = encoders[col].transform([value])[0]
        encoded_values.append(encoded_val)
    
    return np.array(encoded_values).reshape(1, -1)


def decode_prediction(prediction_code):
    """
    Decode the numeric prediction back to a label.
    
    Args:
        prediction_code (int): Numeric prediction from the model.
    
    Returns:
        str: Human-readable prediction ('Good', 'Medium', or 'Poor').
    """
    target_encoder = LabelEncoder()
    target_encoder.fit(['Good', 'Medium', 'Poor'])
    return target_encoder.inverse_transform([prediction_code])[0]


def load_model(model_path):
    """
    Load a trained model from a pickle file.
    
    Args:
        model_path (str): Path to the model pickle file.
    
    Returns:
        object: Loaded model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at '{model_path}'. "
            f"Please run train.py first to train the model."
        )
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    print(f"✅ Model loaded from: {model_path}")
    return model


def save_model(model, model_path):
    """
    Save a trained model to a pickle file.
    
    Args:
        model (object): Trained model to save.
        model_path (str): Path to save the model.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"✅ Model saved to: {model_path}")


def validate_input(input_data):
    """
    Validate user input data before prediction.
    
    Args:
        input_data (dict): Input data dictionary.
    
    Returns:
        tuple: (is_valid, error_message)
    """
    errors = []
    
    for col in FEATURE_COLUMNS:
        if col not in input_data:
            errors.append(f"Missing required field: '{col}'")
        elif input_data[col] not in VALID_VALUES[col]:
            errors.append(
                f"Invalid value '{input_data[col]}' for '{col}'. "
                f"Valid: {VALID_VALUES[col]}"
            )
    
    if errors:
        return False, "; ".join(errors)
    
    return True, None


def get_match_description(match_result):
    """
    Get a human-readable description for a match result.
    
    Args:
        match_result (str): 'Good', 'Medium', or 'Poor'
    
    Returns:
        str: Description of the match quality.
    """
    descriptions = {
        'Good': 'Excellent match! This job aligns well with your skills, experience, and accessibility needs.',
        'Medium': 'Moderate match. This job partially aligns with your profile. Some adjustments may be needed.',
        'Poor': 'Low compatibility. This job may not suit your current skills or accessibility requirements.'
    }
    return descriptions.get(match_result, 'Unknown match result.')
