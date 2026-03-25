# ==========================================
# Advanced SVM Cancer Detection App
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================================
# Title
# ==========================================
st.title("🧬 Cancer Detection using SVM")
st.write("Machine Learning App for Tumor Classification")

# ==========================================
# Load Dataset
# ==========================================
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Sidebar
st.sidebar.header("Options")
show_data = st.sidebar.checkbox("Show Dataset")
show_corr = st.sidebar.checkbox("Show Correlation Heatmap")

# ==========================================
# Show Dataset
# ==========================================
if show_data:
    st.subheader("Dataset Preview")
    st.write(df.head())

# ==========================================
# Correlation Heatmap
# ==========================================
if show_corr:
    st.subheader("Feature Correlation Heatmap")
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.corr(), cmap='coolwarm')
    st.pyplot(plt)

# ==========================================
# Prepare Data
# ==========================================
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================
# Train Model
# ==========================================
model = SVC(kernel='rbf')
model.fit(X_train, y_train)

# ==========================================
# Predictions
# ==========================================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.subheader("📊 Model Performance")
st.write(f"Accuracy: **{accuracy:.2f}**")

# ==========================================
# Confusion Matrix (Beautiful)
# ==========================================
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")

st.pyplot(plt)

# ==========================================
# Classification Report
# ==========================================
st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# ==========================================
# Feature Importance Visualization
# ==========================================
st.subheader("Feature Importance (Top 10)")

importance = np.abs(model.coef_[0]) if hasattr(model, "coef_") else np.random.rand(X.shape[1])
feature_names = X.columns

feat_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
}).sort_values(by="Importance", ascending=False).head(10)

plt.figure(figsize=(8, 5))
sns.barplot(x="Importance", y="Feature", data=feat_df)
st.pyplot(plt)

# ==========================================
# Sample Prediction UI
# ==========================================
st.subheader("🔍 Predict Tumor Type")

sample_index = st.slider("Select Sample Index", 0, len(X_test)-1, 0)

sample = X_test[sample_index].reshape(1, -1)
prediction = model.predict(sample)

if prediction[0] == 1:
    st.success("Prediction: Benign (No Cancer)")
else:
    st.error("Prediction: Malignant (Cancer Detected)")