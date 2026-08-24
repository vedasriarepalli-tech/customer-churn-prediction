# 🏦 Customer Churn Prediction

A Machine Learning classification project that predicts whether a bank customer will **stay with the bank or leave (churn)** based on customer information.

## 🎯 Objective

The goal of this project is to build a Machine Learning model that can predict customer churn.

The model predicts:

- `0` → Customer will Stay
- `1` → Customer will Churn

This can help banks identify customers who may leave and take appropriate actions to retain them.

## 📊 Dataset

This project uses the **Bank Customer Churn Prediction Dataset**.

- Total Customers: 10,000
- Total Features: 14
- Target Column: `Exited`

### Important Features

- CreditScore
- Geography
- Gender
- Age
- Tenure
- Balance
- NumOfProducts
- HasCrCard
- IsActiveMember
- EstimatedSalary

The following columns were removed because they are not useful for prediction:

- RowNumber
- CustomerId
- Surname

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## 🤖 Machine Learning Algorithms

Three classification algorithms were trained and compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

## 🔄 Project Workflow

Dataset
↓
Data Cleaning
↓
Feature Selection
↓
Categorical Encoding
↓
Train-Test Split
↓
Feature Scaling
↓
Model Training
↓
Model Comparison
↓
Best Model Selection
↓
Model Evaluation
↓
Customer Churn Prediction

## 🧹 Data Preprocessing

The dataset was prepared using the following steps:

- Removed unnecessary columns
- Checked missing values
- Converted categorical variables into numerical values
- Split the dataset into training and testing data
- Applied StandardScaler for Logistic Regression

## 🔢 Categorical Encoding

The categorical columns:

- Geography
- Gender

were converted into numerical features using **One-Hot Encoding**.

## 📈 Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.80% | 58.91% | 18.67% | 28.36% |
| Decision Tree | 85.60% | 78.74% | 40.05% | 53.09% |
| **Random Forest** | **86.45%** | **78.33%** | **46.19%** | **58.11%** |

## 🏆 Best Model

**Random Forest** achieved the best overall performance among the three tested models.

### Final Results

- Accuracy: **86.45%**
- Precision: **78.33%**
- Recall: **46.19%**
- F1 Score: **58.11%**

The Random Forest model was selected based on the highest F1 Score among the tested models.

## 📊 Classification Report

The final model produced the following results:

| Class | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| Stay | 0.88 | 0.97 | 0.92 |
| Churn | 0.78 | 0.46 | 0.58 |

## 📊 Visualizations

### Model Comparison

![Model Comparison](model_comparison.png)

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## 🧪 Sample Prediction

The model can predict whether a customer will stay or leave.

Example:

```text
Sample Customer Prediction:
Prediction: Customer will STAY