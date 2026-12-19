
# Heart Disease Prediction System
# Recreated implementation based on the project report

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
DATASET_PATH = "Heart_Disease.csv"

# Change this if your dataset uses another target column name
TARGET_COLUMN = None

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print(df.head())

# 2. Data Cleaning
df = df.drop_duplicates()

if TARGET_COLUMN is None:
    possible_targets = [
        "HeartDisease",
        "Heart_Disease",
        "Heart Disease",
        "target",
        "Target",
        "output",
        "Output"
    ]

    TARGET_COLUMN = next(
        (col for col in possible_targets if col in df.columns),
        None
    )

if TARGET_COLUMN is None:
    raise ValueError(
        "Target column not found. Set TARGET_COLUMN manually."
    )

df = df.dropna(subset=[TARGET_COLUMN])

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# 3. Identify Numerical and Categorical Features
numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

# 4. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Machine Learning Models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=5
    )
}

results = {}

# 7. Train and Evaluate Models
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="weighted",
        zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="weighted",
        zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="weighted",
        zero_division=0
    )

    try:
        probabilities = pipeline.predict_proba(X_test)

        if len(pipeline.classes_) == 2:
            auc = roc_auc_score(
                y_test, probabilities[:, 1]
            )
        else:
            auc = roc_auc_score(
                y_test, probabilities,
                multi_class="ovr", average="weighted"
            )
    except ValueError:
        auc = np.nan

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    }

    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc, 4) if not np.isnan(auc) else "N/A")

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# 8. Compare Model Performance
results_df = pd.DataFrame(results).T

print("\nMODEL COMPARISON")
print(results_df)

results_df.plot(kind="bar", figsize=(10, 6))
plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

# 9. Select Best Model
best_model_name = results_df["Accuracy"].idxmax()

print("\nBest Model:", best_model_name)

# 10. Feature Importance using Permutation
best_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", models[best_model_name])
])

best_pipeline.fit(X_train, y_train)

importance = permutation_importance(
    best_pipeline,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="accuracy"
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean
}).sort_values(
    by="Importance", ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance_df)

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance Analysis")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

print("\nProject execution completed!")
