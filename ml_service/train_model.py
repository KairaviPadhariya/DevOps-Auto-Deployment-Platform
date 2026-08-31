"""
Training script — Phase 3
Starts with Logistic Regression as a baseline, then compares against
Random Forest, per SRS Section 9.3.

Expects a CSV with columns:
lines_added, lines_deleted, files_changed, build_time_sec,
test_pass_rate, commit_message_length, deploy_failed (0/1 label)

Until you have real historical data, use generate_synthetic_data() below
to get something working end-to-end, then swap in real data (e.g. from
TravisTorrent, or your own accumulated pipeline_runs table) once you have it.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

FEATURE_ORDER = [
    "lines_added", "lines_deleted", "files_changed",
    "build_time_sec", "test_pass_rate", "commit_message_length",
]


def generate_synthetic_data(n=2000, seed=42):
    """Placeholder data generator so the pipeline works before real
    historical data has accumulated. Replace with real data ASAP —
    a model trained only on synthetic data has no real predictive value."""
    rng = np.random.default_rng(seed)
    lines_added = rng.exponential(50, n)
    lines_deleted = rng.exponential(30, n)
    files_changed = rng.poisson(3, n) + 1
    build_time_sec = rng.normal(60, 20, n).clip(5, None)
    test_pass_rate = rng.beta(8, 1, n)
    commit_message_length = rng.integers(5, 120, n)

    # Rough synthetic rule: big, low-test-coverage, terse-message changes
    # are riskier. This is just to bootstrap the pipeline — retrain on
    # real outcomes as soon as you have them. Coefficients tuned so the
    # failure rate lands around ~30% (a real dataset is rarely this
    # balanced, but a 1-2% rate gives a degenerate baseline model that's
    # not useful for a demo).
    risk_logit = (
        0.02 * lines_added + 0.025 * lines_deleted + 0.35 * files_changed
        - 4 * test_pass_rate - 0.015 * commit_message_length
    )
    prob_fail = 1 / (1 + np.exp(-(risk_logit - 0.6)))
    deploy_failed = (rng.random(n) < prob_fail).astype(int)

    return pd.DataFrame({
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "files_changed": files_changed,
        "build_time_sec": build_time_sec,
        "test_pass_rate": test_pass_rate,
        "commit_message_length": commit_message_length,
        "deploy_failed": deploy_failed,
    })


def train(df: pd.DataFrame):
    X = df[FEATURE_ORDER]
    y = df["deploy_failed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    best_model, best_name, best_recall = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        print(f"{name}: accuracy={acc:.3f} precision={prec:.3f} recall={rec:.3f} f1={f1:.3f}")

        # SRS 9.5: a missed real failure (false negative) is costlier than
        # a false alarm, so we select on recall.
        if rec > best_recall:
            best_model, best_name, best_recall = model, name, rec

    print(f"\nSelected model: {best_name} (recall={best_recall:.3f})")
    return best_model


if __name__ == "__main__":
    df = generate_synthetic_data()
    model = train(df)
    joblib.dump(model, "model.joblib")
    print("Saved model.joblib")