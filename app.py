import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

st.title("AI Model Failure Analyzer")
st.write("Upload dataset to analyze model mistakes")

file = st.file_uploader("Upload CSV file")

if file is not None:

    # ---------------- DATA ----------------
    data = pd.read_csv(file)
    st.subheader("Dataset Preview")
    st.write(data.head())

    target = st.selectbox("Which column should model predict?", data.columns)
    X = data.drop(columns=[target])
    y = data[target]

    # Detect task
    if y.nunique() < 20:
        task = "classification"
        st.success("Detected task: Classification")
    else:
        task = "regression"
        st.success("Detected task: Regression")

    X = pd.get_dummies(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---------------- MODEL ----------------
    model = RandomForestClassifier(random_state=42) if task=="classification" else RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    # ---------------- PERFORMANCE ----------------
    st.subheader("Model Performance")

    if task == "classification":
        error_rate = (pred != y_test).mean()
        accuracy = 1 - error_rate
        st.write("Accuracy:", round(accuracy,3))
        st.write("Error Rate:", round(error_rate,3))
    else:
        error_rate = np.abs(pred - y_test).mean()
        st.write("Average Prediction Error:", round(error_rate,3))

    # ---------------- FAILURE ANALYSIS ----------------
    st.subheader("Failure Analysis")

    class_ratio = y.value_counts(normalize=True)

    if class_ratio.max() > 0.7:
        st.warning("Dataset is imbalanced")
        st.write(class_ratio)
    else:
        st.success("Dataset seems balanced")

    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)

    st.write("Train Score:", round(train_score,3))
    st.write("Test Score:", round(test_score,3))

    if train_score - test_score > 0.15:
        st.warning("Overfitting detected")
    else:
        st.success("No major overfitting")

    # ---------------- FEATURE IMPORTANCE ----------------
    st.subheader("Important Features")
    feat = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    st.bar_chart(feat.head(10))

    # ---------------- CONFUSION MATRIX ----------------
    if task == "classification":
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        st.pyplot(fig)

    # ---------------- WRONG PREDICTIONS ----------------
    if task == "classification":
        st.subheader("Wrong Predictions")
        results = X_test.copy()
        results["Actual"] = y_test
        results["Predicted"] = pred
        wrong = results[results["Actual"] != results["Predicted"]]
        st.write("Total wrong predictions:", len(wrong))
        st.dataframe(wrong.head(20))

    # ---------------- CONFIDENCE ANALYSIS ----------------
    if task == "classification":
        st.subheader("Prediction Confidence Analysis")
        prob = model.predict_proba(X_test).max(axis=1)

        confidence_df = pd.DataFrame({
            "Actual": y_test,
            "Predicted": pred,
            "Confidence": prob
        })

        wrong_conf = confidence_df[confidence_df["Actual"] != confidence_df["Predicted"]]
        st.write("High confidence wrong predictions:")
        st.dataframe(wrong_conf.sort_values("Confidence", ascending=False).head(10))

    # ---------------- DATA LEAKAGE CHECK ----------------
    st.subheader("Data Leakage Check")
    correlation = pd.concat([X, y], axis=1).corr()[target].abs().sort_values(ascending=False)

    if len(correlation) > 1 and correlation.iloc[1] > 0.95:
        st.error("Possible data leakage detected!")
        st.write(correlation.head())
    else:
        st.success("No obvious leakage detected")

    # ---------------- MODEL COMPARISON ----------------
    if task == "classification":
        lr = LogisticRegression(max_iter=200)
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)

        rf_acc = accuracy_score(y_test, pred)
        lr_acc = accuracy_score(y_test, lr_pred)

        st.subheader("Model Comparison")
        st.write("Random Forest Accuracy:", round(rf_acc,3))
        st.write("Logistic Regression Accuracy:", round(lr_acc,3))

        if lr_acc > rf_acc:
            st.info("Simpler model works better — dataset linear")
        else:
            st.info("Complex model needed — dataset non-linear")

    # ---------------- SUGGESTIONS ----------------
    st.subheader("Model Suggestions")

    if class_ratio.max() > 0.7:
        st.write("• Collect balanced dataset")

    if train_score - test_score > 0.15:
        st.write("• Reduce model complexity")

    if task == "classification" and accuracy < 0.75:
        st.write("• Try feature engineering")

    # ---------------- REPORT ----------------
    report = f"""
MODEL REPORT
Train Score: {train_score}
Test Score: {test_score}
"""
    st.download_button("Download Report", report, file_name="model_report.txt")