# AI Model Failure Analyzer 🔍

A Machine Learning debugging and observability tool that not only trains models but also explains **why they fail**.

Instead of stopping at accuracy, this project diagnoses prediction errors, detects dataset issues, and provides improvement suggestions automatically.

---

## 🚀 Features

- Automatic ML model training on any uploaded dataset
- Classification & Regression detection
- Failure analysis
  - Class imbalance detection
  - Overfitting detection
  - Data leakage detection
- Explainable AI
  - Feature importance visualization
  - Confusion matrix
  - High-confidence wrong predictions
- Model comparison (Random Forest vs Logistic Regression)
- Automated improvement suggestions
- Downloadable performance report

---

## 🛠️ Tech Stack

- Python
- Scikit-learn
- Pandas
- Streamlit
- Matplotlib / Seaborn

---

## 📊 How It Works

1. Upload any CSV dataset
2. Select target column
3. Model trains automatically
4. System analyzes model behavior
5. Shows why predictions fail
6. Suggests improvements

---

## 💡 Motivation

Most ML projects focus on building models.  
In real-world production systems, the real challenge is **debugging failing models**.

This project simulates an ML observability tool that helps engineers understand:
- When model is biased
- When data is leaking
- When model is overfitting
- When features are weak

---

## ▶️ Run Locally

```bash
git clone https://github.com/Shabnoor860/ai-model-failure-analyzer.git
cd ai-model-failure-analyzer
pip install -r requirements.txt
streamlit run app.py
