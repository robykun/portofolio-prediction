import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# =========================
# Load data
# =========================
df = pd.read_csv(
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)

df = df[["Survived", "Pclass", "Sex", "Age", "Fare", "SibSp"]].dropna()

X = df[["Pclass", "Sex", "Age", "Fare", "SibSp"]]
y = df["Survived"]

# =========================
# Train-test split (ANTI LEAKAGE)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# Encoding (fit hanya di train)
# =========================
le_sex = LabelEncoder()

X_train = X_train.copy()
X_test = X_test.copy()

X_train["Sex"] = le_sex.fit_transform(X_train["Sex"])
X_test["Sex"] = le_sex.transform(X_test["Sex"])

# =========================
# Train model
# =========================
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# Save model & encoder
# =========================
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/titanic_model.pkl")
joblib.dump(le_sex, "model/sex_encoder.pkl")

print("✅ Model & encoder saved successfully!")
