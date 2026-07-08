import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report

# ==================== 1. LOAD DATA ====================
print("Loading data...")
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)

# ==================== 2. SPLIT ====================
print("Splitting data...")
X = df.drop(["customerID", "Churn"], axis=1)
y = df["Churn"].map({"Yes": 1, "No": 0})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==================== 3. PREPROCESSING PIPELINE ====================
numeric_features = ["tenure", "MonthlyCharges",
                    "TotalCharges", "SeniorCitizen"]
categorical_features = [
    col for col in X.columns if col not in numeric_features]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore",
     sparse_output=False), categorical_features)
])

# ==================== 4. MODEL PIPELINES ====================
pipe_lr = Pipeline([("preprocessor", preprocessor),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=42))])

pipe_rf = Pipeline([("preprocessor", preprocessor),
                    ("classifier", RandomForestClassifier(random_state=42))])

# ==================== 5. GRID SEARCH ====================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_lr = GridSearchCV(pipe_lr, {
    "classifier__C": [0.1, 1, 10],
    "classifier__solver": ["lbfgs"]
}, cv=cv, scoring="roc_auc", n_jobs=-1)

grid_rf = GridSearchCV(pipe_rf, {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [10, 20, None]
}, cv=cv, scoring="roc_auc", n_jobs=-1)

print("Starting Grid Search for Logistic Regression...")
grid_lr.fit(X_train, y_train)

print("Starting Grid Search for Random Forest...")
grid_rf.fit(X_train, y_train)

# ==================== 6. EVALUATE ====================
print("\nEvaluating models...")
for name, grid in [("LogisticRegression", grid_lr), ("RandomForest", grid_rf)]:
    y_proba = grid.best_estimator_.predict_proba(X_test)[:, 1]
    y_pred = grid.best_estimator_.predict(X_test)
    print(f"\n=== {name} ===")
    print(f"Best ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Best Params: {grid.best_params_}")
    print(classification_report(y_test, y_pred))

# ==================== 7. EXPORT BEST ====================
best_model = grid_rf.best_estimator_ if grid_rf.best_score_ > grid_lr.best_score_ else grid_lr.best_estimator_
joblib.dump(best_model, "churn_pipeline.pkl")
print("\nExported best model to: churn_pipeline.pkl")
