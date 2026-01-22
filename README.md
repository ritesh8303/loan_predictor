Project Overview
Loan approval prediction using machine learning on a banking dataset to assess credit risk. Binary classification model helps automate decisions, reducing manual review time by 70% in simulated tests. Technologies: Python, Pandas, Scikit-learn, Streamlit (for demo app), deployed on AWS/Heroku.
​

Key Features
Data preprocessing: Handles missing values, outliers, encoding categoricals (e.g., Gender, Married).

Models compared: Logistic Regression (baseline), Random Forest, XGBoost—best F1-score 0.85.

Interactive dashboard: Predict loan status via Streamlit app with visualizations.

Evaluation: Cross-validation, confusion matrix, ROC-AUC for robust performance.

Installation & Usage
bash
git clone https://github.com/ritesh8303/loan_predictor.git
cd loan_predictor
pip install -r requirements.txt
streamlit run app.py
Upload test data (CSV: Gender, Income, etc.) to get instant predictions.
​

Results
Model	Accuracy	F1-Score	Deployment Ready
Logistic	0.78	0.76	No
Random Forest	0.84	0.83	Yes
XGBoost	0.86	0.85	Yes 
​
Tech Stack & Skills
Data: Pandas, NumPy, Matplotlib/Seaborn.

ML: Scikit-learn, XGBoost.

App: Streamlit, Plotly.
