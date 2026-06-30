import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Churn Prediction", layout="wide")

st.title("Customer Churn Prediction")

file = st.file_uploader("Upload CSV file", type=["csv"])

if file:
    df = pd.read_csv("Churn_Modelling.csv")

    st.subheader("Dataset Preview")
    st.write(df.head())

    # Check required column
    if 'Churn' not in df.columns:
        st.error("Dataset must contain 'Churn' column")
        st.stop()

    # Drop ID column safely
    for col in ['CustomerID', 'ID']:
        if col in df.columns:
            df = df.drop(col, axis=1)

    # Handle missing values
    df = df.dropna()

    # Encode categorical columns (fix: separate encoder per column)
    for col in df.select_dtypes(include='object').columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    # Split features & target
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    st.subheader("Model Accuracy")
    st.write(f"{acc:.2f}")

    # Classification report
    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))

    # Confusion matrix (NEW)
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)

    fig_cm, ax_cm = plt.subplots()
    ax_cm.imshow(cm)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    for i in range(len(cm)):
        for j in range(len(cm[0])):
            ax_cm.text(j, i, cm[i, j], ha='center', va='center')
    st.pyplot(fig_cm)

    # Feature importance
    st.subheader("Feature Importance")
    importance = model.feature_importances_

    feat_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importance
    }).sort_values(by='Importance', ascending=True)

    fig, ax = plt.subplots()
    ax.barh(feat_df['Feature'], feat_df['Importance'])
    ax.set_title("Feature Importance")
    st.pyplot(fig)