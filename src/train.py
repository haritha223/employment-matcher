"""
Training script for the Employment Matcher System.
Trains a Random Forest Classifier on the jobs dataset and saves the model.
"""

import os
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import load_data, preprocess_data, save_model, FEATURE_COLUMNS

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'jobs.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'model.pkl')


def train_model():
    """Train the Random Forest model and save it."""
    
    print("=" * 60)
    print("  Employment Matcher - Model Training")
    print("=" * 60)
    
    # Step 1: Load data
    print("\n📂 Loading dataset...")
    df = load_data(DATA_PATH)
    print(f"   Records: {len(df)}")
    print(f"   Features: {FEATURE_COLUMNS}")
    print(f"\n   Match Result Distribution:")
    for label, count in df['match_result'].value_counts().items():
        print(f"   - {label}: {count} ({count/len(df)*100:.1f}%)")
    
    # Step 2: Preprocess data
    print("\n🔄 Preprocessing data...")
    X, y = preprocess_data(df)
    print(f"   Feature matrix shape: {X.shape}")
    print(f"   Target array shape: {y.shape}")
    
    # Step 3: Split data
    print("\n✂️  Splitting data (80% train / 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Step 4: Train Random Forest model
    print("\n🌲 Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("   Training complete!")
    
    # Step 5: Evaluate model
    print("\n📊 Model Evaluation:")
    print("-" * 40)
    
    # Training accuracy
    train_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, train_pred)
    print(f"   Training Accuracy: {train_acc:.4f}")
    
    # Testing accuracy
    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    print(f"   Testing Accuracy:  {test_acc:.4f}")
    
    # Cross-validation
    print("\n🔁 Cross-Validation (5-fold)...")
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"   CV Scores: {cv_scores}")
    print(f"   Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # Classification report
    target_names = ['Good', 'Medium', 'Poor']
    print("\n📋 Classification Report:")
    print(classification_report(y_test, test_pred, target_names=target_names))
    
    # Confusion Matrix
    print("📉 Confusion Matrix:")
    cm = confusion_matrix(y_test, test_pred)
    print(f"   {'':>10} {'Good':>8} {'Medium':>8} {'Poor':>8}")
    for i, row in enumerate(cm):
        print(f"   {target_names[i]:>10} {row[0]:>8} {row[1]:>8} {row[2]:>8}")
    
    # Feature importance
    print("\n🔍 Feature Importance:")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    for rank, idx in enumerate(indices):
        print(f"   {rank+1}. {FEATURE_COLUMNS[idx]}: {importances[idx]:.4f}")
    
    # Step 6: Save model
    print(f"\n💾 Saving model...")
    save_model(model, MODEL_PATH)
    
    print("\n" + "=" * 60)
    print("  ✅ Training Complete!")
    print(f"  Model saved to: {MODEL_PATH}")
    print("=" * 60)
    
    return model


if __name__ == '__main__':
    train_model()
