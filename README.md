# 🩺 Diabetes Prediction System Using Machine Learning

An end-to-end machine learning project that predicts diabetes
classification using patient demographic information and clinical
measurements.

The project implements Logistic Regression, handles class imbalance,
and provides an interactive web application built with Streamlit.

## Project Overview

Diabetes is a chronic medical condition that requires timely
identification and appropriate medical management.

This project demonstrates how machine learning can analyze clinical
measurements to classify diabetes status.

The system uses Logistic Regression to generate predictions based
on laboratory measurements and patient characteristics.

**Note:** This project is intended for educational and research
purposes. It is not a clinically validated diagnostic tool.

---

## Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Identify relationships between clinical features.
- Handle missing values and investigate outliers.
- Address class imbalance using balanced class weights.
- Build a Logistic Regression classification model.
- Evaluate model performance using classification metrics.
- Develop an interactive Streamlit prediction application.

---

## Dataset Information

The dataset contains patient demographic information and
clinical laboratory measurements.

### Input Features

| Feature | Description |
|---------|-------------|
| Gender | Patient gender |
| AGE | Patient age |
| Urea | Blood urea |
| Cr | Serum creatinine |
| HbA1c | Glycated hemoglobin |
| Chol | Total cholesterol |
| TG | Triglycerides |
| HDL | High-density lipoprotein |
| LDL | Low-density lipoprotein |
| VLDL | Very-low-density lipoprotein |
| BMI | Body Mass Index |

### Target Variable

`CLASS` - Binary diabetes classification label.

---

## Class Imbalance

The dataset contains an imbalanced target distribution.

| Class | Samples | Percentage |
|-------|---------|------------|
| 0 | 103 | 10.3% |
| 1 | 897 | 89.7% |

A model predicting only the majority class would achieve
89.7% accuracy without correctly identifying minority-class cases.

To address this problem, balanced class weights were used
during Logistic Regression training.

```python
LogisticRegression(
    class_weight='balanced',
    random_state=42,
    max_iter=1000
)
```

---

## Exploratory Data Analysis

Exploratory Data Analysis was performed to understand
the dataset and identify meaningful patterns.

### Analysis Performed

- Dataset structure and summary statistics
- Missing value analysis
- Feature distribution analysis
- Correlation heatmap
- Pairplot visualization
- Class distribution analysis
- Outlier investigation

### Key Observations

1. HbA1c showed a positive correlation with CLASS (0.50).
2. BMI showed a positive correlation with CLASS (0.49).
3. Age showed a moderate positive correlation with CLASS (0.36).
4. Cholesterol-related features showed weaker individual correlations.
5. The target variable exhibited significant class imbalance.

---

## Data Preprocessing

The following preprocessing steps were implemented:

1. Removed irrelevant identifier columns.
2. Encoded the categorical Gender feature.
3. Separated input features and target variable.
4. Performed stratified train-test splitting.
5. Standardized input features using StandardScaler.

### Train-Test Split

- Training Data: 80%
- Testing Data: 20%
- Random State: 42

Stratified sampling was used to preserve class proportions
in both training and testing datasets.

---

## Machine Learning Model

### Logistic Regression

Logistic Regression was selected as a classification
algorithm for predicting diabetes status.

To address class imbalance, the following configuration
was used:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    class_weight='balanced',
    random_state=42,
    max_iter=1000
)
```

Feature standardization was performed using StandardScaler.

---

## Model Performance

The Logistic Regression model achieved the following
results on the test dataset.

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| 0 | 0.78 | 1.00 | 0.88 | 21 |
| 1 | 1.00 | 0.97 | 0.98 | 179 |
| Macro Average | 0.89 | 0.98 | 0.93 | 200 |
| Weighted Average | 0.98 | 0.97 | 0.97 | 200 |

### Overall Performance

| Metric | Score |
|--------|-------|
| Accuracy | 97% |
| Macro F1-Score | 93% |
| Weighted F1-Score | 97% |
| Minority Class Recall | 100% |
| Minority Class F1-Score | 88% |

### Key Findings

- Achieved 97% classification accuracy.
- Successfully identified all 21 minority-class observations
  in the test dataset.
- Achieved a macro F1-score of 0.93.
- Balanced class weighting improved minority-class detection.

These results represent performance on the available test
dataset and do not establish clinical reliability.

---

## Streamlit Web Application

An interactive application was developed using Streamlit.

### Features

- User-friendly interface for entering patient information.
- Input fields for clinical laboratory measurements.
- Automatic feature standardization.
- Real-time machine learning predictions.
- Display of predicted class probabilities.

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Logistic Regression | Classification |
| StandardScaler | Feature standardization |
| Joblib | Model serialization |
| Streamlit | Web application |
| Jupyter Notebook | Development and analysis |

---

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/diabetes-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd diabetes-prediction
```


### 3. Run the Streamlit Application

```bash
streamlit run diabetes_prediction.py
```

The application will open in your browser.

---

## Disclaimer

This project is developed for educational and machine
learning research purposes only.

Predictions should not be considered medical diagnoses
or substitutes for professional medical advice.

---

## Author

**Atul Gaurav**

Machine Learning | Data Science | Python
