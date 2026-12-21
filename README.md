# Loan Risk Intelligence

### Machine Learning-Based Loan Default Prediction & Borrower Risk Assessment

🚀 **[Live Demo – Try the Application](https://loan-risk-intelligence-xpbmamg3edctreqse3zgny.streamlit.app/)**

## 📌 Project Overview

Loan Risk Intelligence is a machine learning-powered application designed to predict loan default risk and support borrower risk assessment.

The application uses trained classification models and borrower information to generate predictions and provide insights through an interactive Streamlit dashboard.

It also includes model evaluation metrics, classification reports, and confusion matrix visualizations to understand model performance.

## ✨ Key Features

- **Loan Default Prediction:** Predicts whether a borrower is likely to default.
- **Borrower Risk Assessment:** Evaluates borrower risk using machine learning.
- **Model Evaluation Dashboard:** Displays accuracy, precision, recall, and F1-score.
- **Confusion Matrix:** Visualizes correct and incorrect predictions.
- **Classification Report:** Provides class-wise model performance.
- **Interactive Interface:** Easy-to-use Streamlit application.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Persistence | Joblib |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## 📊 Model Performance

The following results are from the held-out test set of the tuned Logistic Regression model.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 73% |
| Default Recall | 52% |
| Default Precision | 28% |
| Default F1-score | 0.37 |

### Confusion Matrix

| | Predicted Non-default | Predicted Default |
|---|---:|---:|
| Actual Non-default | 3,546 | 1,060 |
| Actual Default | 378 | 417 |

The model identifies 417 out of 795 actual defaulters in the test set. Its relatively low default precision indicates that some borrowers flagged as potential defaulters are not actual defaulters.

## 📁 Project Structure

```text
loan-risk-intelligence/
│
├── app.py
├── requirements.txt
├── README.md
│
├── loan_risk_artifacts/
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   ├── best_threshold.pkl
│   └── input_schema.json
│
└── sample_data/
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/srijita-codes/loan-risk-intelligence.git
```

**2. Navigate to the project directory**

```bash
cd loan-risk-intelligence
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

The application will open in your local browser.

## 🎯 Project Objectives

- Apply machine learning to loan default prediction.
- Understand borrower risk patterns.
- Evaluate classification models using appropriate performance metrics.
- Build an interactive application for exploring model predictions.
- Demonstrate the application of data science in financial risk assessment.

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only. Predictions should not be used as the sole basis for real-world lending, credit approval, or financial decisions.

## 👩‍💻 Author

**Srijita Dan**

B.Tech – Computer Science and Engineering

- GitHub: [@srijita-codes](https://github.com/srijita-codes)
- LinkedIn: [Srijita Dan](https://www.linkedin.com/in/srijita-dan-59b63333b/)

---

⭐ If you find this project interesting, feel free to explore the repository and try the live demo!
