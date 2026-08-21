# 👥 HR Employee Attrition Prediction

## 📌 Project Overview

This project focuses on predicting **employee attrition** using machine learning techniques. The goal is to identify whether an employee is likely to leave the organization based on demographic, job-related, and work-related features.

The project covers the complete machine learning workflow, including data exploration, preprocessing, feature encoding, scaling, class imbalance handling using SMOTE, model training, evaluation, cross-validation, and hyperparameter tuning.

---

## 🎯 Objectives

- Analyze employee data and identify patterns related to attrition
- Perform exploratory data analysis (EDA)
- Handle duplicate records and outliers
- Encode categorical variables
- Scale numerical features
- Handle class imbalance using SMOTE
- Train and compare multiple classification models
- Evaluate models using Accuracy, Precision, Recall, and F1-score
- Perform cross-validation and hyperparameter tuning

---

## 📂 Dataset

The project uses the **HR Employee Attrition dataset**.

### Dataset Summary

- **Total Records:** 1,470
- **Total Features:** 35
- **Target Variable:** `Attrition`

The target variable indicates whether an employee has left the organization:

- `Yes` → Employee left the organization
- `No` → Employee stayed with the organization

The dataset contains demographic, professional, and workplace-related features such as:

- Age
- Business Travel
- Department
- Distance From Home
- Education
- Job Role
- Job Satisfaction
- Monthly Income
- OverTime
- Work-Life Balance
- Years at Company
- Total Working Years
- Years in Current Role

---

## ⚙️ Workflow

### 1️⃣ Data Loading

- Loaded the dataset using Pandas
- Examined the dataset structure
- Checked dataset shape, columns, and data types
- Generated summary statistics

### 2️⃣ Data Cleaning

- Checked for missing values
- Removed duplicate records
- Detected and handled outliers using the **Interquartile Range (IQR)** method

### 3️⃣ Exploratory Data Analysis

Performed exploratory analysis using:

- Distribution plots for numerical features
- Attrition count plots
- Attrition analysis by Job Role
- Box plots for numerical variables
- Correlation heatmap

### 4️⃣ Feature Engineering and Preprocessing

Applied:

- Label Encoding for categorical features
- One-Hot Encoding
- StandardScaler for feature scaling

### 5️⃣ Train-Test Split

The dataset was divided into:

- **80% Training Data**
- **20% Testing Data**

A fixed `random_state=42` was used for reproducibility.

### 6️⃣ Handling Class Imbalance

The dataset was balanced using **SMOTE (Synthetic Minority Over-sampling Technique)** on the training data.

### 7️⃣ Machine Learning Models

The following classification algorithms were trained and compared:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)

---

## 📊 Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **81.34%** | 70.00% | 24.14% | **35.90%** |
| Decision Tree | 68.66% | 27.59% | **27.59%** | 27.59% |
| Random Forest | 80.60% | **100.00%** | 10.34% | 18.75% |
| KNN | 78.36% | 50.00% | 3.45% | 6.45% |

### 🏆 Best Model

Based on the test results, **Logistic Regression achieved the highest test accuracy (81.34%) and F1-score (35.90%)** among the evaluated models.

Random Forest achieved **100% precision**, but its recall was only **10.34%**, meaning it identified relatively few of the actual attrition cases.

---

## 🔄 Cross-Validation

A 5-fold cross-validation was performed using the Random Forest model.

**Mean Cross-Validation Score: 84.03%**

---

## 🔧 Hyperparameter Tuning

Hyperparameter tuning was performed for the Random Forest classifier using:

- GridSearchCV
- RandomizedSearchCV

### GridSearchCV Best Parameters

```python
{
    'max_depth': 10,
    'n_estimators': 100
}
