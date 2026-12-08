# Loan Approval Predictor

A small learning project: predicting loan approval (credit risk) from applicant data with scikit-learn, shown in a simple Streamlit demo.

## What it does
- Cleans the data: missing values, outliers, and encoding of categorical fields (e.g. Gender, Married).
- Trains and compares classification models (Logistic Regression as the baseline, plus tree-based models).
- Evaluates with cross-validation, a confusion matrix and ROC-AUC.
- Streamlit demo: enter applicant details and get a predicted loan status.

## Files
- `portfolio_dss.py` - analysis and model code
- `appp.py` - Streamlit app wrapper
- `index.html` - static page for the demo

## Run locally
```bash
git clone https://github.com/ritesh8303/loan_predictor.git
cd loan_predictor
pip install pandas numpy scikit-learn streamlit
streamlit run appp.py
```

## Tech stack
Python, Pandas, NumPy, scikit-learn, Matplotlib/Seaborn, Streamlit.

## Note
This is an early portfolio project built while learning ML. For my current, production-style work see [DataForge](https://github.com/ritesh8303/dataforge).
