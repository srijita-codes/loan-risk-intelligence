import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Risk Intelligence", page_icon="🏦", layout="wide")
BASE_DIR = "loan_risk_artifacts"

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "best_model.pkl"))
    preprocessor = joblib.load(os.path.join(BASE_DIR, "preprocessor.pkl"))
    threshold = float(joblib.load(os.path.join(BASE_DIR, "best_threshold.pkl")))
    with open(os.path.join(BASE_DIR, "input_schema.json"), encoding="utf-8") as f:
        schema = json.load(f)
    return model, preprocessor, threshold, schema

try:
    model, preprocessor, threshold, schema = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the trained model files: {exc}")
    st.info("Keep app.py in the same folder as the loan_risk_artifacts folder.")
    st.stop()

# These are the concise inputs shown to users. All other model features are
# still supplied from the training schema's defaults, so the existing
# 27-feature model and preprocessor remain compatible.
VISIBLE_FIELDS = {
    "Loan details": ["loan_amnt", "term", "int_rate", "grade"],
    "Income & employment": ["annual_inc", "emp_length", "home_ownership"],
    "Credit profile": ["purpose", "dti", "delinq_2yrs", "revol_util", "credit_history_years"],
}

FIELD_HELP = {
    "loan_amnt": "Requested loan amount.",
    "term": "Loan repayment term, in months if represented numerically.",
    "int_rate": "Annual interest rate, as represented in the dataset.",
    "grade": "Loan grade assigned in the source dataset.",
    "annual_inc": "Borrower's annual income.",
    "emp_length": "Length of employment.",
    "home_ownership": "Borrower's home ownership status.",
    "purpose": "Purpose of the loan.",
    "dti": "Debt-to-income ratio.",
    "delinq_2yrs": "Number of delinquencies in the past two years.",
    "revol_util": "Revolving credit utilisation.",
    "credit_history_years": "Length of credit history in years.",
}

st.title("🏦 Loan Risk Intelligence")
st.caption("AI-powered loan default prediction and borrower risk assessment")
st.info("Enter a few key borrower details. The model's remaining required inputs are populated using documented dataset defaults.")

# Start with every feature populated using the exact schema defaults.
# The advanced section lets users replace those defaults with known values.
input_data = {field: details["default"] for field, details in schema.items()}
visible_field_names = {field for fields in VISIBLE_FIELDS.values() for field in fields}
advanced_fields = [field for field in schema.keys() if field not in visible_field_names]

with st.form("loan_prediction_form"):
    st.subheader("Borrower information")
    st.caption("Enter the 12 key details below. Open Advanced borrower details to review or replace the remaining model inputs; their dataset defaults are pre-filled.")

    for section, fields in VISIBLE_FIELDS.items():
        with st.expander(f"{section} · {len(fields)} fields", expanded=(section == "Loan details")):
            cols = st.columns(2)
            for idx, field in enumerate(fields):
                if field not in schema:
                    st.warning(f"The trained schema does not contain '{field}'. This input was skipped.")
                    continue
                details = schema[field]
                label = field.replace("_", " ").title()
                with cols[idx % 2]:
                    if details["type"] == "numeric":
                        lo = float(details.get("min", 0))
                        hi = float(details.get("max", max(float(details["default"]), lo + 1)))
                        default = float(details["default"])
                        default = min(max(default, lo), hi)
                        value = st.number_input(
                            label, min_value=lo, max_value=hi, value=default,
                            help=FIELD_HELP.get(field, "")
                        )
                    else:
                        options = details["options"]
                        default = details["default"]
                        index = options.index(default) if default in options else 0
                        value = st.selectbox(label, options, index=index,
                                             help=FIELD_HELP.get(field, ""))
                    input_data[field] = value

    with st.expander(f"Advanced borrower details · {len(advanced_fields)} additional fields", expanded=False):
        st.caption("These fields are part of the trained model. Defaults are pre-filled from the training schema. Change them when you have reliable borrower information; do not guess.")
        advanced_cols = st.columns(2)
        for idx, field in enumerate(advanced_fields):
            details = schema[field]
            label = field.replace("_", " ").title()
            with advanced_cols[idx % 2]:
                if details["type"] == "numeric":
                    lo = float(details.get("min", 0))
                    hi = float(details.get("max", max(float(details["default"]), lo + 1)))
                    default = float(details["default"])
                    default = min(max(default, lo), hi)
                    value = st.number_input(
                        label, min_value=lo, max_value=hi, value=default,
                        help="Pre-filled with the training-schema default. Replace it with the borrower's actual value when known.",
                        key=f"advanced_{field}"
                    )
                else:
                    options = details["options"]
                    default = details["default"]
                    index = options.index(default) if default in options else 0
                    value = st.selectbox(
                        label, options, index=index,
                        help="Pre-filled with the training-schema default. Replace it with the borrower's actual value when known.",
                        key=f"advanced_{field}"
                    )
                input_data[field] = value

    submitted = st.form_submit_button("🔍 Predict loan default risk", use_container_width=True)

if submitted:
    try:
        # Preserve the exact feature order used by the trained preprocessor.
        input_df = pd.DataFrame([{field: input_data[field] for field in schema.keys()}])
        processed = preprocessor.transform(input_df)
        probability = float(model.predict_proba(processed)[0, 1])
        prediction = int(probability >= threshold)

        st.divider()
        st.subheader("Prediction results")
        c1, c2, c3 = st.columns(3)
        c1.metric("Estimated default probability", f"{probability:.2%}")
        c2.metric("Classification threshold", f"{threshold:.2%}")
        c3.metric("Model outcome", "Flagged" if prediction else "Not flagged")
        st.progress(min(max(probability, 0.0), 1.0))
        if prediction:
            st.warning("The estimated probability meets or exceeds the model's classification threshold.")
        else:
            st.success("The estimated probability is below the model's classification threshold.")
        st.caption("This is an experimental model estimate, not a lending decision. It should not be used as the sole basis for approving or rejecting a loan. Any advanced inputs left unchanged still use training-schema defaults, which may affect the prediction.")
    except Exception as exc:
        st.error(f"Prediction error: {exc}")

# -------------------------------
# MODEL PERFORMANCE DASHBOARD
# -------------------------------

st.divider()
st.header("📊 Model Performance Dashboard")
st.caption(
    "Held-out test-set evaluation for the tuned Logistic Regression model "
    "at the selected classification threshold."
)

metric_cols = st.columns(4)
metric_cols[0].metric("Accuracy", "73%")
metric_cols[1].metric("Default recall", "52%")
metric_cols[2].metric("Default precision", "28%")
metric_cols[3].metric("Default F1-score", "0.37")

st.subheader("Classification report")
report = pd.DataFrame(
    {
        "Precision": [0.90, 0.28, 0.59, 0.81],
        "Recall": [0.77, 0.52, 0.65, 0.73],
        "F1-score": [0.83, 0.37, 0.60, 0.76],
        "Support": [4606, 795, 5401, 5401],
    },
    index=["Non-default (0)", "Default (1)", "Macro average", "Weighted average"],
)
st.dataframe(report.style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1-score": "{:.2f}"}), use_container_width=True)

st.subheader("Confusion matrix")
confusion = np.array([[3546, 1060], [378, 417]])
confusion_df = pd.DataFrame(
    confusion,
    index=["Actual non-default", "Actual default"],
    columns=["Predicted non-default", "Predicted default"],
)
st.dataframe(confusion_df, use_container_width=True)

st.subheader("What these results mean")
st.info(
    "The model correctly identifies 417 of 795 actual defaulters in the test set "
    "(52% recall). It also incorrectly flags 1,060 non-defaulters. The 28% "
    "precision for the default class means that many flagged cases are not "
    "actual defaulters. This model is an educational prototype and must not "
    "be used on its own for real lending decisions."
)
st.caption(
    "These figures are the test-set results supplied for this project. "
    "Recalculate them after retraining the model or changing its threshold."
)

st.divider()
st.caption("Loan Risk Intelligence | Machine Learning Project")
