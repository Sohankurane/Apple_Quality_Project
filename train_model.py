"""
Apple Quality Prediction Model Training Script
This script trains multiple ML models and saves the best one
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("APPLE QUALITY PREDICTION - MODEL TRAINING")
print("="*60)

# Load Dataset
print("\n[1/8] Loading dataset...")
df = pd.read_csv('apple_quality_relabeled.csv')
print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# Check for missing values
print("\n[2/8] Checking missing values...")
missing = df.isnull().sum()
print(missing)

if missing.sum() > 0:
    print(f"⚠️  Found {missing.sum()} missing values. Dropping them...")
    df = df.dropna()
    print(f"✅ After cleaning: {df.shape[0]} rows remaining")
else:
    print("✅ No missing values found!")

# Drop A_id if exists
if 'A_id' in df.columns:
    df = df.drop('A_id', axis=1)

# Encode target variable - EXPLICIT MAPPING
print("\n[3/8] Encoding target variable...")
# Map: 'bad' = 0, 'good' = 1
df['Quality'] = df['Quality'].map({'bad': 0, 'good': 1})
print(f"✅ Target encoded: bad=0, good=1")
print(f"   Unique values: {df['Quality'].unique()}")

# Split features and target
X = df.drop('Quality', axis=1)
y = df['Quality']

# Split and scale data
print("\n[4/8] Splitting and scaling data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"✅ Training set: {X_train_scaled.shape}, Test set: {X_test_scaled.shape}")

# Train models
print("\n[5/8] Training models...")
models = {}

# Decision Tree
print("   → Training Decision Tree...")
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_scaled, y_train)
dt_pred = dt_model.predict(X_test_scaled)
dt_acc = accuracy_score(y_test, dt_pred)
models['Decision Tree'] = {'model': dt_model, 'accuracy': dt_acc, 'predictions': dt_pred}
print(f"      Accuracy: {dt_acc:.4f}")

# Random Forest
print("   → Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)
rf_acc = accuracy_score(y_test, rf_pred)
models['Random Forest'] = {'model': rf_model, 'accuracy': rf_acc, 'predictions': rf_pred}
print(f"      Accuracy: {rf_acc:.4f}")

# XGBoost
print("   → Training XGBoost...")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train_scaled, y_train)
xgb_pred = xgb_model.predict(X_test_scaled)
xgb_acc = accuracy_score(y_test, xgb_pred)
models['XGBoost'] = {'model': xgb_model, 'accuracy': xgb_acc, 'predictions': xgb_pred}
print(f"      Accuracy: {xgb_acc:.4f}")

# Logistic Regression
print("   → Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_acc = accuracy_score(y_test, lr_pred)
models['Logistic Regression'] = {'model': lr_model, 'accuracy': lr_acc, 'predictions': lr_pred}
print(f"      Accuracy: {lr_acc:.4f}")

# Print classification reports
print("\n[6/8] Generating classification reports...")
for name, data in models.items():
    print(f"\n{'='*60}")
    print(f"{name.upper()} CLASSIFICATION REPORT")
    print('='*60)
    print(classification_report(y_test, data['predictions']))

# Compare models
print("\n[7/8] Model comparison:")
print("-"*60)
comparison = pd.DataFrame({
    'Model': list(models.keys()),
    'Accuracy': [data['accuracy'] for data in models.values()]
})
comparison = comparison.sort_values('Accuracy', ascending=False)
print(comparison.to_string(index=False))
print("-"*60)

# Find best model
best_model_name = comparison.iloc[0]['Model']
best_model = models[best_model_name]['model']
best_accuracy = comparison.iloc[0]['Accuracy']

print(f"\n🏆 Best Model: {best_model_name} with accuracy: {best_accuracy:.4f}")

# Save the best model
print("\n[8/8] Saving models...")
with open('xg.pkl', 'wb') as file:
    pickle.dump(xgb_model, file)  # Saving XGBoost as per requirement
print("✅ Model saved as 'xg.pkl'")

with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)
print("✅ Scaler saved as 'scaler.pkl'")

#with open('label_encoder.pkl', 'wb') as file:
#    pickle.dump(le, file)
#print("✅ Label encoder saved as 'label_encoder.pkl'")

# Test prediction
print("\n" + "="*60)
print("TESTING SAMPLE PREDICTION")
print("="*60)
sample_input = [[7.5, 180, 8, 7, 9, 8, 5.5]]
sample_scaled = scaler.transform(sample_input)
prediction = xgb_model.predict(sample_scaled)
print(f"Sample Input: Size=7.5, Weight=180, Sweetness=8, Crunchiness=7,")
print(f"              Juiciness=9, Ripeness=8, Acidity=5.5")
print(f"Prediction: {'✅ Good Quality' if prediction[0] == 1 else '❌ Bad Quality'}")

print("\n" + "="*60)
print("🎉 MODEL TRAINING COMPLETE!")
print("="*60)
print("Next step: Run 'python app.py' to start the Flask application")
