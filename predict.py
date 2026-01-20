import joblib
import pandas as pd
from db import conn, cursor

# -----------------------------
# Load ML artifacts
# -----------------------------
try:
    model = joblib.load("model.pkl")
    gender_enc = joblib.load("gender.pkl")
    activity_enc = joblib.load("activity.pkl")
    target_enc = joblib.load("target.pkl")
except FileNotFoundError as e:
    print(f"❌ File not found: {e.filename}. Make sure all ML artifacts exist.")
    raise e
except Exception as e:
    print(f"❌ Error loading ML artifacts: {e}")
    raise e

# -----------------------------
# Helper: detect primary key of users table
# -----------------------------
def get_users_pk():
    try:
        cursor.execute("""
            SELECT a.attname
            FROM pg_index i
            JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
            WHERE i.indrelid = 'users'::regclass AND i.indisprimary;
        """)
        pk = cursor.fetchone()
        if pk:
            return pk[0]
        else:
            raise Exception("Cannot find primary key for 'users' table")
    except Exception as e:
        print("❌ Error fetching primary key:", e)
        raise e

# -----------------------------
# Ensure predictions table exists
# -----------------------------
def create_predictions_table(user_pk):
    try:
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS predictions (
                id SERIAL PRIMARY KEY,
                user_id INT NOT NULL REFERENCES users({user_pk}) ON DELETE CASCADE,
                bmi FLOAT NOT NULL,
                category VARCHAR(50) NOT NULL
            );
        """)
        conn.commit()
        print("✅ Predictions table ensured successfully.")
    except Exception as e:
        conn.rollback()
        print("❌ Error creating predictions table:", e)
        raise e

# -----------------------------
# Initial setup
# -----------------------------
users_pk = get_users_pk()
create_predictions_table(users_pk)

# -----------------------------
# Prediction & storage function
# -----------------------------
def predict_and_store(age, gender, height, weight, activity):
    """
    Predict BMI category, calculate BMI, and store in database.

    Returns:
        bmi (float): Calculated BMI
        category (str): Predicted BMI category / recommendation
    """
    try:
        # Validate categorical inputs
        if gender not in gender_enc.classes_:
            raise ValueError(f"Invalid gender '{gender}'. Options: {list(gender_enc.classes_)}")
        if activity not in activity_enc.classes_:
            raise ValueError(f"Invalid activity level '{activity}'. Options: {list(activity_enc.classes_)}")

        # Encode categorical features
        g_enc = gender_enc.transform([gender])[0]
        a_enc = activity_enc.transform([activity])[0]

        # Prepare input like training data
        input_df = pd.DataFrame(
            [[age, g_enc, weight, height, a_enc]],
            columns=["age", "gender_enc", "weight", "height", "activity_enc"]
        )

        # Predict category
        pred_encoded = model.predict(input_df)
        category = target_enc.inverse_transform(pred_encoded)[0]

        # Calculate BMI
        bmi = round(weight / ((height / 100) ** 2), 2)

        # Insert user into database and get ID
        cursor.execute(
            f"""
            INSERT INTO users (age, gender, height, weight, activity)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING {users_pk};
            """,
            (age, gender, height, weight, activity)
        )
        user_id = cursor.fetchone()[0]

        # Store prediction
        cursor.execute(
            """
            INSERT INTO predictions (user_id, bmi, category)
            VALUES (%s, %s, %s);
            """,
            (user_id, bmi, category)
        )
        conn.commit()

        return bmi, category

    except Exception as e:
        conn.rollback()
        print("❌ Error in prediction & storage:", e)
        raise e

# -----------------------------
# Example test
# -----------------------------
if __name__ == "__main__":
    test_bmi, test_category = predict_and_store(24, "Female", 167, 65, "Medium")
    print(f"✅ Test BMI: {test_bmi}, Predicted Category: {test_category}")
