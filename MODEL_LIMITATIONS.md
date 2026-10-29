# Model Limitations — SRS §9.5

## 1. Training Data Limitations

| Concern | Details |
|---------|---------|
| **Dataset size** | 10,319 workflow runs from 12 public repositories. Not representative of all software projects. |
| **Class imbalance** | ~10.4% failure rate (1,069/10,319). Under-represented failures may cause low recall. |
| **Repository diversity** | 12 repositories with different CI patterns; leave-one-repo-out results should not be used to infer cross-repository reliability. |
| **Temporal coverage** | Data from a single time period. Software delivery patterns change over time. |
| **Feature availability** | Some features (`commits_last_7_days`, `commits_last_30_days`, `previous_workflow_failure_count`) are approximated from commit history; exact GitHub Actions-level metrics may differ. |

## 2. Model Architecture Limitations

- **Random Forest** was selected over Logistic Regression based on temporal validation average precision.
- The model uses **median imputation with missingness indicators** for missing numeric features. When many features are null (e.g., first push with no commit history), predictions revert toward the dataset mean.
- **One-hot encoding** of the `event` categorical feature ignores unseen categories. A new event type would be treated the same as all-zeros.
- The model has **no temporal awareness** — it treats each prediction independently without modeling time-series trends or seasonality.

## 3. Prediction Quality

- **Threshold selection**: The default classification threshold (0.5) was chosen during training. Operators should configure `FAILURE_CLASSIFICATION_THRESHOLD` based on their own cost tradeoff between false blocks (developer friction) and false passes (deployment risk).
- **Calibration**: Predicted probabilities are not calibrated. A predicted 0.7 does not mean a 70% chance of failure in real-world deployment. Probabilities should be interpreted as relative risk rankings, not absolute frequencies.
- **Feature contributions** (FR15) use leave-one-out perturbation, which does not account for feature interactions. The sum of contributions will not exactly equal the prediction score.

## 4. Deployment Context

- The model was trained on **GitHub Actions** workflow outcomes. It predicts the likelihood of a *CI/CD pipeline failure*, not the quality of the deployed application.
- Post-deployment health (CPU, memory, error rate, latency) is monitored separately by the anomaly detector (FR12) and is **not part of the ML model's training data**.
- **Risk gating** is a binary decision based on a single threshold. There is no nuanced "partial deployment" or canary analysis.

## 5. Known Gaps

1. **No concept drift detection**: The model does not detect when the input distribution shifts away from training data.
2. **No retraining pipeline**: While `scripts/export_training_data.py` exports labelled data, there is no automated retraining trigger.
3. **No A/B testing**: The platform does not compare gated vs. non-gated deployments to measure the model's real impact on deployment success.
4. **No per-repository tuning**: All repositories share a single global model. Repository-specific patterns are not captured.
5. **Cross-repository performance varies**: Some repos in training had very high or very low failure rates, which biases the model's global threshold.

## 6. Recommendations

- **Monitor gated decisions** against actual deployment outcomes before changing thresholds.
- **Retrain periodically** using exported training data after significant operational changes.
- **Start with the fallback score** (`FALLBACK_RISK_SCORE=0.45`) for new repositories until enough historical data accumulates.
- **Review contributions** (FR15 bar chart) to understand why a particular push was scored high or low — but do not over-interpret small contribution values.
