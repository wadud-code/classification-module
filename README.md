# Loan Default Classification Demo

A small, reproducible Python project demonstrating a binary classification workflow with scikit-learn. It compares several classifiers for predicting a loan-default label using income, loan amount, and missed-payment count.

> **Important:** The project uses only eight hand-written synthetic examples. The resulting scores are for demonstrating code, not for assessing creditworthiness or making financial decisions. A real project needs a suitable, representative dataset, careful validation, and an assessment of fairness and applicable regulations.

## What it demonstrates

- Inspecting a tabular dataset and its class distribution
- Stratified train/test splitting
- Scaling features inside model pipelines to avoid preprocessing leakage
- Comparing baseline classifiers on a common holdout split
- Reporting a confusion matrix, classification report, and predicted probabilities
- Stratified cross-validation for logistic regression

## Requirements

- Python 3.10 or newer
- pip

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Project layout

```text
.
├── .github/
│   └── workflows/
│       └── tests.yml
├── tests/
│   └── test_main.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

## Next steps for a real modeling project

Replace the in-script demo data with a documented, appropriately licensed dataset. Add data-quality checks, establish a meaningful baseline, use metrics suited to the problem (such as precision, recall, and ROC-AUC), and validate the model with enough representative data before drawing conclusions.
