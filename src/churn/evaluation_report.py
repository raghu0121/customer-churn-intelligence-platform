
"""Generate a technical report from verified evaluation results."""

from src.churn.config import PROJECT_ROOT

from src.churn.final_visualization import (
    load_final_results,
    METRIC_LABELS,
)


REPORTS_DIR = PROJECT_ROOT / "reports"

REPORT_PATH = (
    REPORTS_DIR / "model_evaluation_report.md"
)


def create_metrics_table(
    results: dict,
) -> str:
    """Create a Markdown performance comparison table."""

    development = results["development_metrics"]

    test = results["test_metrics"]

    lines = [
        "| Metric | Development OOF | Held-out Test | Change |",
        "|---|---:|---:|---:|",
    ]

    for key, label in METRIC_LABELS.items():

        development_score = development[key]

        test_score = test[key]

        difference = (
            test_score - development_score
        )

        lines.append(
            f"| {label} "
            f"| {development_score:.4f} "
            f"| {test_score:.4f} "
            f"| {difference:+.4f} |"
        )

    return "\n".join(lines)


def calculate_business_metrics(
    results: dict,
) -> dict:
    """Calculate aggregate customer targeting statistics."""

    counts = results["test_confusion_matrix"]

    tn = counts["true_negatives"]

    fp = counts["false_positives"]

    fn = counts["false_negatives"]

    tp = counts["true_positives"]

    total = tn + fp + fn + tp

    if total != results["test_observations"]:

        raise ValueError(
            "Confusion matrix total mismatch."
        )

    actual_churners = tp + fn

    actual_non_churners = tn + fp

    flagged = tp + fp

    not_flagged = tn + fn

    return {

        "total_customers": total,

        "actual_churners": actual_churners,

        "actual_non_churners":
            actual_non_churners,

        "flagged_customers": flagged,

        "not_flagged_customers": not_flagged,

        "detected_churners": tp,

        "missed_churners": fn,

        "false_alerts": fp,

        "targeting_rate": flagged / total,

        "detection_rate":
            tp / actual_churners,

        "targeting_precision":
            tp / flagged,

        "specificity":
            tn / actual_non_churners,

        "majority_baseline_accuracy":
            actual_non_churners / total,

        "targeting_lift":
            (tp / flagged)
            / (actual_churners / total),
    }


def generate_report(
    results: dict,
) -> str:
    """Construct the complete Markdown evaluation report."""

    business = calculate_business_metrics(
        results
    )

    metrics_table = create_metrics_table(
        results
    )

    test = results["test_metrics"]

    development = results["development_metrics"]

    parameters = results["model_parameters"]

    counts = results["test_confusion_matrix"]

    f1_gap = (
        test["f1"] - development["f1"]
    )

    auc_gap = (
        test["roc_auc"] - development["roc_auc"]
    )

    accuracy_improvement = (
        test["accuracy"]
        - business["majority_baseline_accuracy"]
    )

    report = f"""# Customer Churn Intelligence Platform

## Final Machine Learning Evaluation Report

## 1. Executive Summary

The selected model is an optimized Random Forest
classifier integrated with a reusable preprocessing
pipeline.

The model achieved a held-out ROC-AUC of
{test['roc_auc']:.4f}, an F1-score of
{test['f1']:.4f}, and a recall of
{test['recall']:.2%}.

The classification threshold was fixed at
{results['threshold']:.2f} using training-partition
out-of-fold predictions before final test evaluation.

## 2. Dataset and Experimental Design

| Parameter | Value |
|---|---:|
| Training observations | {results['training_observations']} |
| Test observations | {results['test_observations']} |
| Total labelled observations | {results['training_observations'] + results['test_observations']} |
| Test proportion | {results['test_size']:.0%} |
| Random state | {results['random_state']} |
| Classification threshold | {results['threshold']:.2f} |

Preprocessing and model fitting were performed using
the training partition only.

Model development used five-fold stratified
cross-validation.

## 3. Selected Model Configuration

| Hyperparameter | Value |
|---|---|
| Model | {results['model_name']} |
| Number of trees | {parameters['n_estimators']} |
| Maximum depth | {parameters['max_depth']} |
| Minimum samples per leaf | {parameters['min_samples_leaf']} |
| Minimum samples per split | {parameters['min_samples_split']} |
| Maximum features | {parameters['max_features']} |
| Splitting criterion | {parameters['criterion']} |
| Class weight | {parameters['class_weight']} |

## 4. Development versus Held-out Performance

{metrics_table}

![Development versus Test](figures/development_vs_test.png)

The F1-score changed by {f1_gap:+.4f}, while
ROC-AUC changed by {auc_gap:+.4f}.

The results suggest reasonably consistent performance
on this particular data split. They do not establish
generalization to independent future populations.

## 5. Confusion Matrix

| Actual / Predicted | No Churn | Churn |
|---|---:|---:|
| No Churn | {counts['true_negatives']} | {counts['false_positives']} |
| Churn | {counts['false_negatives']} | {counts['true_positives']} |

![Final Confusion Matrix](figures/final_confusion_matrix.png)

## 6. Majority-Class Baseline

An always-No-Churn classifier would achieve an
accuracy of
{business['majority_baseline_accuracy']:.2%}
on this test partition, while detecting no churners.

The selected model improves accuracy by
{accuracy_improvement * 100:.2f} percentage points
relative to this theoretical majority-class baseline.

## 7. Business Interpretation

| Business Indicator | Result |
|---|---:|
| Evaluated customers | {business['total_customers']} |
| Actual churners | {business['actual_churners']} |
| Customers flagged | {business['flagged_customers']} |
| Customers not flagged | {business['not_flagged_customers']} |
| Detected churners | {business['detected_churners']} |
| Missed churners | {business['missed_churners']} |
| False alerts | {business['false_alerts']} |
| Targeting rate | {business['targeting_rate']:.2%} |
| Churn detection rate | {business['detection_rate']:.2%} |
| Targeting precision | {business['targeting_precision']:.2%} |
| Specificity | {business['specificity']:.2%} |
| Targeting lift | {business['targeting_lift']:.2f}x |

![Retention Targeting](figures/retention_targeting.png)

The model could support customer prioritization for
retention campaigns.

Actual customer retention, intervention effectiveness
and financial savings have not been measured.

## 8. Computational Performance

| Operation | Time in seconds |
|---|---:|
| Training | {results['training_time_seconds']:.4f} |
| Test prediction | {results['prediction_time_seconds']:.4f} |

These measurements represent a single local execution
and are hardware-dependent.

## 9. Reproducibility

Dataset SHA-256 fingerprint:

`{results['dataset_sha256']}`

The experiment uses a fixed random state, reusable
preprocessing pipeline and saved model configuration.

## 10. Limitations

"""

    for limitation in results["limitations"]:

        report += f"- {limitation}\n"

    report += """
- Development metrics may be optimistic because model
  and threshold selection reused cross-validation folds.
- External and temporal validation have not been performed.
- The classification threshold optimizes F1 rather than
  measured business costs.
- Comprehensive production testing remains incomplete.
- Historical project redistribution permissions require
  confirmation.

## 11. Conclusion

The modernized churn prediction pipeline provides a
reproducible foundation for customer churn analysis
and retention decision support.

Further work includes model artifact export,
inference validation, explainability, probability
calibration, API integration and deployment.
"""

    return report


def save_report(
    report: str,
) -> None:
    """Save the generated Markdown document."""

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    print("Saved:", REPORT_PATH)


if __name__ == "__main__":

    results = load_final_results()

    business = calculate_business_metrics(
        results
    )

    report = generate_report(results)

    save_report(report)

    print("\n========== BUSINESS METRICS ==========")

    print(
        "Customers evaluated:",
        business["total_customers"],
    )

    print(
        "Customers flagged:",
        business["flagged_customers"],
    )

    print(
        "Detected churners:",
        business["detected_churners"],
    )

    print(
        "Missed churners:",
        business["missed_churners"],
    )

    print(
        f"Targeting rate: "
        f"{business['targeting_rate']:.2%}"
    )

    print(
        f"Targeting lift: "
        f"{business['targeting_lift']:.2f}x"
    )

    print(
        f"Majority baseline accuracy: "
        f"{business['majority_baseline_accuracy']:.2%}"
    )

    print("\n========== VALIDATION ==========")

    print(
        "Report exists:",
        REPORT_PATH.is_file(),
    )

    print(
        "Report size:",
        REPORT_PATH.stat().st_size,
        "bytes",
    )

    print(
        "Report sections:",
        sum(
            line.startswith("## ")
            for line in report.splitlines()
        ),
    )

    print("Model retrained: False")

    print("Held-out evaluation repeated: False")

    print(
        "\nEvaluation report generated successfully."
    )
