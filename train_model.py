import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# 1. Generate full-range dataset
# -----------------------------
np.random.seed(42)

rows = 5000

data = pd.DataFrame({
    "age": np.random.randint(5, 80, rows),          # age: 5–80
    "gender": np.random.choice(["male", "female"], rows),
    "weight": np.random.randint(20, 120, rows),     # kg
    "height": np.random.randint(120, 200, rows),    # cm
    "activity": np.random.choice(
        ["low", "medium", "high"],
        rows
    )
})

# Nutrition goal (target)
def decide_target(row):
    bmi = row["weight"] / ((row["height"] / 100) ** 2)
    if bmi < 18.5:
        return "weight_gain"
    elif bmi < 25:
        return "maintain"
    else:
        return "weight_loss"

data["target"] = data.apply(decide_target, axis=1)

# -----------------------------
# 2. Encode categorical columns
# -----------------------------
gender_enc = LabelEncoder()
activity_enc = LabelEncoder()
target_enc = LabelEncoder()

data["gender_enc"] = gender_enc.fit_transform(data["gender"])
data["activity_enc"] = activity_enc.fit_transform(data["activity"])
data["target_enc"] = target_enc.fit_transform(data["target"])

# -----------------------------
# 3. Train ML model
# -----------------------------
X = data[["age", "gender_enc", "weight", "height", "activity_enc"]]
y = data["target_enc"]

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)
model.fit(X, y)

# -----------------------------
# 4. Save ML artifacts
# -----------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(gender_enc, open("gender.pkl", "wb"))
pickle.dump(activity_enc, open("activity.pkl", "wb"))
pickle.dump(target_enc, open("target.pkl", "wb"))

print("✅ Training complete")
print("✅ model.pkl, gender.pkl, activity.pkl, target.pkl created")
