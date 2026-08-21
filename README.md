# Customer Churn Prediction

Traditional machine learning project using Python and Scikit-learn to analyze customer data and classify churn.

## Workflow
Data loading → cleaning → EDA → preprocessing → model training → evaluation.

## Technologies
Python, Pandas, Matplotlib, Scikit-learn

## Model
Logistic Regression baseline with numerical imputation/scaling and categorical imputation/one-hot encoding.

## Dataset
Place your CSV at `data/customer_churn.csv`. The target column must be `Churn` and use `Yes/No` or `1/0`.

Do not commit private or licensed data to a public repository. Add the original dataset attribution/source when applicable.

## Run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python customer_churn_prediction.py
```

## Outputs
The script creates EDA and model-evaluation files in `outputs/`.

## Resume-ready description
Performed exploratory data analysis and applied machine learning techniques to analyze customer datasets, identify relevant patterns, and support data-driven insights.
