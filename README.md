# Customer Churn Intelligence Platform

**Machine Learning | Customer Analytics | Retention Decision Support**

## 1. Project Overview

The Customer Churn Intelligence Platform is an educational machine learning project designed to identify customers who may discontinue their telecommunications services.

The platform combines customer data analysis, machine learning, risk assessment and an interactive web application to support customer retention decisions.

This project modernizes a historical C-DAC internship project as part of an academic portfolio for Erasmus Mundus 2027 applications.

## 2. Internship Background

- **Organization:** C-DAC, Bengaluru
- **Domain:** Machine Learning and Containerization
- **Original project title:** Development of Churn Prediction ML Application and Deployment through Containerization
- **Historical project period:** 2024
- **Modernization period:** December 2026

The original internship objective was to study customer churn prediction and explore containerized machine learning application deployment.

The current modernization focuses on reproducible machine learning, improved evaluation methodology, modular software architecture and a functional local prediction application.

The historical internship project is preserved separately in a private archive.

## 3. Business Problem

Customer churn occurs when customers discontinue their relationship with a service provider.

Identifying customers with elevated churn risk can help organizations prioritize customer engagement and investigate potential retention opportunities.

The project addresses the following questions:

- Which customer characteristics are associated with churn?
- How effectively can machine learning identify potential churners?
- How can classification thresholds influence retention targeting?
- How can trained machine learning models be integrated into an interactive application?

## 4. Dataset

The project uses historical telecommunications customer churn data.

| Dataset characteristic | Value |
|---|---:|
| Labelled customer records | 5,043 |
| Input features | 19 |
| Non-churn customers | 3,707 |
| Churn customers | 1,336 |
| Churn rate | 26.49% |
| Additional unlabelled records | 2,000 |
| Training observations | 4,034 |
| Held-out test observations | 1,009 |

Customer features include:

- Demographic information
- Customer tenure
- Contract information
- Telephone services
- Internet services
- Technical support
- Billing information
- Payment methods

Customer identifiers are excluded from model training.

The additional unlabelled records are not used to calculate supervised model evaluation metrics.

Raw datasets and individual customer records are not distributed with this repository.

## 5. System Architecture

```mermaid
flowchart TD
    A[Customer Dataset] --> B[Data Validation]
    B --> C[Exploratory Data Analysis]
    B --> D[Stratified Train-Test Split]
    D --> E[Training Partition]
    D --> F[Held-out Test Partition]
    E --> G[Preprocessing Pipeline]
    G --> H[Model Comparison and Tuning]
    H --> I[Threshold Optimization]
    I --> J[Selected Random Forest Pipeline]
    J --> K[Held-out Evaluation]
    F --> K
    J --> L[Controlled Refit and Serialization]
    L --> M[Gradio Application]
    N[Customer Inputs] --> M
    M --> O[Churn Risk Assessment]
    O --> P[Suggested Retention Actions]
```

## 6. Data Engineering and Exploratory Analysis

The data analysis workflow includes:

- Dataset loading and inspection
- Missing-value analysis
- Duplicate-record verification
- Customer identifier validation
- Class distribution analysis
- Descriptive statistical analysis
- Customer tenure analysis
- Monthly charge analysis
- Exploratory visualizations

### Data Quality Findings

| Data quality characteristic | Result |
|---|---:|
| Labelled records | 5,043 |
| Unique customer identifiers | 5,043 |
| Duplicate records | 0 |
| Missing TotalCharges values | 8 |

All eight missing TotalCharges values in the labelled dataset were associated with customers having zero tenure.

### Exploratory Findings

| Customer characteristic | Non-churn customers | Churn customers |
|---|---:|---:|
| Average tenure | 37.74 months | 18.24 months |
| Average monthly charges | 61.44 | 75.21 |

Observed patterns include shorter average customer tenure and higher average monthly charges among churn customers.

These observations represent statistical associations rather than causal relationships.

## 7. Machine Learning Methodology

### Data Preprocessing

The preprocessing pipeline includes:

- Numerical data cleaning
- Missing-value imputation
- Numerical feature scaling
- One-hot categorical encoding
- Handling previously unseen categorical values
- Consistent training and inference transformations

Preprocessing is fitted within the training workflow to reduce data leakage.

### Model Development

The following models and configurations were evaluated:

- Majority-class baseline
- Logistic Regression
- Class-weighted Logistic Regression
- Random Forest
- Class-weighted Random Forest
- Hyperparameter-tuned models

Model development used stratified five-fold cross-validation.

Hyperparameter searches used average precision as the selection metric.

### Classification Threshold Optimization

Rather than relying exclusively on the default classification threshold of 0.50, the modernization evaluated alternative thresholds using out-of-fold predictions from the training partition.

The final classification threshold was selected using F1-score optimization.

This approach considers the trade-off between identifying potential churners and incorrectly flagging customers who are unlikely to churn.

### Final Model

The selected model is a tuned Random Forest Classifier.

| Parameter | Value |
|---|---|
| Number of trees | 100 |
| Maximum depth | 10 |
| Minimum samples per leaf | 4 |
| Minimum samples split | 2 |
| Maximum features | log2 |
| Splitting criterion | entropy |
| Random state | 42 |
| Classification threshold | 0.33 |

## 8. Model Evaluation

The selected model configuration was evaluated on a stratified held-out test partition containing 1,009 customer

## 9. Interactive Web Application

The Gradio application provides interactive customer information entry, automatic preprocessing, estimated churn risk, threshold-based classification and illustrative retention recommendations.

### Manual Application Testing

| Test scenario | Estimated churn probability | Prediction |
|---|---:|---|
| High-risk customer | 62.02% | CHURN |
| Low-risk customer | 2.58% | STAY |

Both fictional customer profiles were successfully tested in the original modernization environment.

## 10. Technologies Used

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Gradio
- Git and GitHub
- VS Code

## 11. Project Structure

```text
customer-churn-intelligence-platform/
├── src/
│   ├── app/
│   │   └── app.py
│   └── churn/
│       └── Machine learning and analytics modules
├── reports/
│   ├── metrics/
│   │   ├── final_evaluation.json
│   │   └── selected_model.json
│   └── model_evaluation_report.md
├── requirements-modern.txt
├── .gitignore
└── README.md
```

Historical notebooks, raw datasets, trained model artifacts and original development history are excluded from this portfolio repository.

## 12. Installation and Execution

Create a Python 3.12 virtual environment using Windows Command Prompt:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-modern.txt
```

The original authorized labelled dataset must be placed at:

```text
src/notebook/data/clean_train.csv
```

The dataset is not distributed with this repository. The export workflow verifies its fingerprint against the recorded evaluation results.

Generate the trained pipeline:

```cmd
python -m src.churn.model_serialization
```

The generated artifact is stored locally at `artifacts/churn_pipeline.joblib`.

Launch the application:

```cmd
python -m src.app.app
```

Open http://127.0.0.1:7860 in a web browser.

Only trusted serialized model artifacts should be loaded.

## 13. Modernization Contributions

- Migration to a modern Python environment
- Modular data loading and validation
- Exploratory data analysis
- Leakage-aware preprocessing pipelines
- Stratified cross-validation
- Class imbalance evaluation
- Hyperparameter tuning
- Classification threshold optimization
- Held-out model evaluation
- Preprocessing robustness testing
- Unified pipeline serialization
- Interactive Gradio application
- Technical documentation

These contributions describe the December 2026 modernization rather than claiming original authorship of the historical project.

### Supporting Reports

- [Final evaluation results](reports/metrics/final_evaluation.json)
- [Selected model configuration](reports/metrics/selected_model.json)
- [Technical evaluation report](reports/model_evaluation_report.md)

## 14. Limitations

- Generalization beyond the historical telecommunications dataset has not been established.
- Exploratory analysis included the complete labelled dataset before final model evaluation.
- Predicted probabilities have not been calibrated.
- The application uses a controlled refit of the evaluated model configuration.
- Application testing is limited to basic manual scenarios.
- Retention recommendations are illustrative rather than validated business interventions.
- Comparable historical model performance has not been independently verified.
- The separate portfolio repository has not undergone independent installation testing.
- Full reproducibility requires authorized access to the original dataset.
- Production deployment and modern containerization are outside the completed scope.

## 15. Original Source and Attribution

The historical internship project is based on ChurnPredict Pro, originally developed by Solomon Nyamson.

Original repository: https://github.com/snyamson/P4-ChurnPredict-Pro

Original author: Solomon Nyamson

The original README declares the MIT License. However, the corresponding license file and applicable redistribution permissions have not been independently confirmed.

The historical documentation and development history are preserved in a separate private internship archive.

## 16. Academic Portfolio Purpose

This project demonstrates practical experience in applied machine learning, customer analytics, statistical analysis, model evaluation, modular software development and responsible interpretation of predictive models.

It forms part of an academic portfolio for postgraduate study and Erasmus Mundus 2027 applications.

## 17. Project Status

| Milestone | Status |
|---|---|
| Machine learning modernization | Completed |
| Model evaluation | Completed |
| Model serialization | Completed |
| Local application integration | Completed |
| Basic application testing | Completed |
| Technical documentation | Completed |
| Production deployment | Not completed |
| Independent portfolio testing | Pending |
| Public redistribution permission | Pending confirmation |

---

**Customer Churn Intelligence Platform**

C-DAC Internship Project Modernization | December 2026

Academic Portfolio | Erasmus Mundus 2027