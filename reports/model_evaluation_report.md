# Customer Churn Intelligence Platform

## Final Machine Learning Evaluation Report

## 1. Executive Summary

The selected model is an optimized Random Forest
classifier integrated with a reusable preprocessing
pipeline.

The model achieved a held-out ROC-AUC of
0.8488, an F1-score of
0.6346, and a recall of
74.16%.

The classification threshold was fixed at
0.33 using training-partition
out-of-fold predictions before final test evaluation.

## 2. Dataset and Experimental Design

| Parameter | Value |
|---|---:|
| Training observations | 4034 |
| Test observations | 1009 |
| Total labelled observations | 5043 |
| Test proportion | 20% |
| Random state | 42 |
| Classification threshold | 0.33 |

Preprocessing and model fitting were performed using
the training partition only.

Model development used five-fold stratified
cross-validation.

## 3. Selected Model Configuration

| Hyperparameter | Value |
|---|---|
| Model | Random Forest Tuned |
| Number of trees | 100 |
| Maximum depth | 10 |
| Minimum samples per leaf | 4 |
| Minimum samples per split | 2 |
| Maximum features | log2 |
| Splitting criterion | entropy |
| Class weight | None |

## 4. Development versus Held-out Performance

| Metric | Development OOF | Held-out Test | Change |
|---|---:|---:|---:|
| Accuracy | 0.7791 | 0.7740 | -0.0051 |
| Balanced Accuracy | 0.7708 | 0.7636 | -0.0071 |
| Precision | 0.5622 | 0.5546 | -0.0075 |
| Recall | 0.7530 | 0.7416 | -0.0115 |
| F1-score | 0.6437 | 0.6346 | -0.0091 |
| ROC-AUC | 0.8500 | 0.8488 | -0.0012 |
| Average Precision | 0.6671 | 0.6556 | -0.0115 |

![Development versus Test](figures/development_vs_test.png)

The F1-score changed by -0.0091, while
ROC-AUC changed by -0.0012.

The results suggest reasonably consistent performance
on this particular data split. They do not establish
generalization to independent future populations.

## 5. Confusion Matrix

| Actual / Predicted | No Churn | Churn |
|---|---:|---:|
| No Churn | 583 | 159 |
| Churn | 69 | 198 |

![Final Confusion Matrix](figures/final_confusion_matrix.png)

## 6. Majority-Class Baseline

An always-No-Churn classifier would achieve an
accuracy of
73.54%
on this test partition, while detecting no churners.

The selected model improves accuracy by
3.87 percentage points
relative to this theoretical majority-class baseline.

## 7. Business Interpretation

| Business Indicator | Result |
|---|---:|
| Evaluated customers | 1009 |
| Actual churners | 267 |
| Customers flagged | 357 |
| Customers not flagged | 652 |
| Detected churners | 198 |
| Missed churners | 69 |
| False alerts | 159 |
| Targeting rate | 35.38% |
| Churn detection rate | 74.16% |
| Targeting precision | 55.46% |
| Specificity | 78.57% |
| Targeting lift | 2.10x |

![Retention Targeting](figures/retention_targeting.png)

The model could support customer prioritization for
retention campaigns.

Actual customer retention, intervention effectiveness
and financial savings have not been measured.

## 8. Computational Performance

| Operation | Time in seconds |
|---|---:|
| Training | 0.4675 |
| Test prediction | 0.0345 |

These measurements represent a single local execution
and are hardware-dependent.

## 9. Reproducibility

Dataset SHA-256 fingerprint:

`052f506ed896e52af98a864848fed7945106bfdbc0bd0e83d8871f0f38836537`

The experiment uses a fixed random state, reusable
preprocessing pipeline and saved model configuration.

## 10. Limitations

- Exploratory analysis previously included the complete labelled dataset.
- Model and threshold selection used the training partition.
- Predicted probabilities have not been calibrated.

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
