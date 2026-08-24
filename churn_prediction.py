import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("Churn_Modelling.csv")

print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nChurn Distribution:")
print(df["Exited"].value_counts())

df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

df = pd.get_dummies(
    df,
    columns=["Geography", "Gender"],
    drop_first=True
)

X = df.drop("Exited", axis=1)
y = df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        max_depth=5
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []

for name, model in models.items():

    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.round(4))

plt.figure(figsize=(10, 6))

results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(kind="bar")

plt.title("Customer Churn Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("model_comparison.png")
plt.close()

best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(),
    "Model"
]

print("\nBest Model:", best_model_name)

best_model = models[best_model_name]

if best_model_name == "Logistic Regression":
    best_model.fit(X_train_scaled, y_train)
    final_pred = best_model.predict(X_test_scaled)
else:
    best_model.fit(X_train, y_train)
    final_pred = best_model.predict(X_test)

print("\nFinal Results:")
print("Accuracy :", round(accuracy_score(y_test, final_pred), 4))
print("Precision:", round(precision_score(y_test, final_pred), 4))
print("Recall   :", round(recall_score(y_test, final_pred), 4))
print("F1 Score :", round(f1_score(y_test, final_pred), 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        final_pred,
        target_names=["Stay", "Churn"]
    )
)

cm = confusion_matrix(y_test, final_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Stay", "Churn"],
    yticklabels=["Stay", "Churn"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Customer Churn Confusion Matrix")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.close()

print("\nGraphs saved successfully!")

new_customer = X_test.iloc[[0]]

if best_model_name == "Logistic Regression":
    prediction = best_model.predict(
        scaler.transform(new_customer)
    )[0]
else:
    prediction = best_model.predict(new_customer)[0]

print("\nSample Customer Prediction:")

if prediction == 1:
    print("Prediction: Customer will CHURN")
else:
    print("Prediction: Customer will STAY")