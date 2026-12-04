
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("=" * 60)
print("                  AquaSentinel AI")
print("          Advanced Machine Learning Evaluation")
print("=" * 60)

# 1. Create model output folder
os.makedirs("models", exist_ok=True)

# 2. Load dataset
data = pd.read_csv("data/water_potability.csv")

X = data.drop("Potability", axis=1)
y = data["Potability"]

feature_names = X.columns.tolist()

print("\nDataset loaded successfully!")
print("Total records:", len(data))
print("Total features:", len(feature_names))

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Define machine learning models
models = {
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        ))
    ]),

    "Extra Trees": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ])
}

results = []
trained_models = {}

# 5. Train and evaluate models
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    macro_f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2),
        "Precision (Class 1)": round(precision * 100, 2),
        "Recall (Class 1)": round(recall * 100, 2),
        "F1 (Class 1)": round(f1 * 100, 2),
        "Macro F1": round(macro_f1 * 100, 2)
    })

    trained_models[name] = model

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1 Score: {f1 * 100:.2f}%")
    print(f"Macro F1: {macro_f1 * 100:.2f}%")

# 6. Compare models
comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n" + "=" * 60)
print("                  MODEL COMPARISON")
print("=" * 60)
print(comparison.to_string(index=False))

# 7. Select best model
best_model_name = comparison.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nSelected Model:", best_model_name)

# 8. Predict using selected model
best_predictions = best_model.predict(X_test)

# 9. Detailed classification report
report = classification_report(
    y_test,
    best_predictions,
    labels=[0, 1],
    target_names=["Non-Potable", "Potable"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    "models/classification_report.csv"
)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    best_predictions,
    labels=[0, 1],
    target_names=["Non-Potable", "Potable"],
    zero_division=0
))

# 10. Confusion matrix
cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=[0, 1]
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Non-Potable", "Actual Potable"],
    columns=["Predicted Non-Potable", "Predicted Potable"]
)

cm_df.to_csv("models/confusion_matrix.csv")

print("\nCONFUSION MATRIX")
print(cm_df)

# 11. Feature importance
classifier = best_model.named_steps["classifier"]

if hasattr(classifier, "feature_importances_"):
    importance_values = classifier.feature_importances_
    importance_method = "Tree-based feature importance"

elif hasattr(classifier, "coef_"):
    importance_values = abs(classifier.coef_[0])
    importance_method = "Absolute logistic regression coefficients"

else:
    importance_values = None
    importance_method = "Not available"

if importance_values is not None:

    importance_df = pd.DataFrame({
        "Parameter": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        "models/feature_importance.csv",
        index=False
    )

    print("\nFEATURE IMPORTANCE")
    print("Method:", importance_method)
    print(importance_df.to_string(index=False))

else:
    print("\nFeature importance is not available.")

# 12. Save model comparison
comparison.to_csv(
    "models/model_comparison.csv",
    index=False
)

# 13. Save selected model
joblib.dump(
    best_model,
    "models/water_quality_model.pkl"
)

# 14. Save selected model name
with open("models/best_model_name.txt", "w") as file:
    file.write(best_model_name)

print("\n" + "=" * 60)
print("       AQUASENTINEL AI TRAINING COMPLETED!")
print("=" * 60)

print("\nSelected Model:", best_model_name)
print("Saved model and evaluation files in the models folder.")

print("\nGenerated files:")
print("1. water_quality_model.pkl")
print("2. model_comparison.csv")
print("3. confusion_matrix.csv")
print("4. classification_report.csv")
print("5. feature_importance.csv")
print("6. best_model_name.txt")
