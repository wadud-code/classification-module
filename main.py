"""Compare a few classifiers on a small, illustrative loan-default dataset."""

from typing import Dict

import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLUMNS = ["income", "loan_amount", "missed_payments"]
TARGET_COLUMN = "default"
RANDOM_STATE = 42


def create_demo_dataset() -> pd.DataFrame:
    """Return the tiny, hand-written dataset used for this learning demo."""
    return pd.DataFrame(
        {
            "income": [2000, 8000, 3000, 6500, 4000, 9000, 5000, 2500],
            "loan_amount": [5000, 3000, 7000, 4000, 6000, 5000, 8000, 4500],
            "missed_payments": [4, 0, 3, 0, 2, 0, 1, 5],
            "default": ["Yes", "No", "Yes", "No", "Yes", "No", "No", "Yes"],
        }
    )


def create_models() -> Dict[str, object]:
    """Build fresh classifier instances for a reproducible comparison."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=3)
        ),
        "Naive Bayes": GaussianNB(),
        "Support Vector Machine": make_pipeline(StandardScaler(), SVC()),
        "Gradient Boosting": HistGradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
    }


def compare_models(data: pd.DataFrame) -> Dict[str, float]:
    """Fit classifiers on one stratified split and return their accuracies."""
    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    scores = {}
    for name, model in create_models().items():
        model.fit(x_train, y_train)
        scores[name] = accuracy_score(y_test, model.predict(x_test))
    return scores


def cross_validate_logistic_regression(data: pd.DataFrame) -> pd.Series:
    """Return stratified cross-validation accuracy for logistic regression."""
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    )
    folds = StratifiedKFold(
        n_splits=2, shuffle=True, random_state=RANDOM_STATE
    )
    return cross_val_score(
        model,
        data[FEATURE_COLUMNS],
        data[TARGET_COLUMN],
        cv=folds,
        scoring="accuracy",
    )


def main() -> None:
    data = create_demo_dataset()
    print("Demo dataset (8 synthetic examples; not for real-world decisions):")
    print(data.to_string(index=False))
    print(f"\nDataset shape: {data.shape}")
    print("\nMissing values:")
    print(data.isnull().sum().to_string())
    print("\nClass distribution:")
    print(data[TARGET_COLUMN].value_counts().to_string())

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    logistic_model = create_models()["Logistic Regression"]
    logistic_model.fit(x_train, y_train)
    predictions = logistic_model.predict(x_test)

    print("\nLogistic regression holdout results:")
    print("Actual labels:    ", y_test.to_list())
    print("Predicted labels: ", predictions.tolist())
    print("Class order:      ", logistic_model.classes_.tolist())
    print("Predicted probabilities:")
    print(logistic_model.predict_proba(x_test))
    print("Confusion matrix (labels: No, Yes):")
    print(confusion_matrix(y_test, predictions, labels=["No", "Yes"]))
    print("Classification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("Classifier comparison (same tiny holdout set):")
    for name, score in compare_models(data).items():
        print(f"  {name}: {score:.2f}")

    cv_scores = cross_validate_logistic_regression(data)
    print("\nLogistic regression cross-validation:")
    print(f"  Fold scores: {cv_scores}")
    print(f"  Mean accuracy: {cv_scores.mean():.2f}")
    print(
        "\nNote: these scores are only a code demonstration. "
        "The dataset is far too small for meaningful model evaluation."
    )


if __name__ == "__main__":
    main()