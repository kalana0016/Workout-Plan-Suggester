import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# ---------- Step 1: Load dataset ----------
df = pd.read_csv("exercises.csv")
print("Dataset loaded!")
print(df.head())

# ---------- Step 2: Create difficulty column ----------
# Assign synthetic difficulty based on body part (you can customize this later)
def assign_difficulty(row):
    if row['bodyPart'] in ['waist', 'upper legs']:
        return 1  # easy
    elif row['bodyPart'] in ['upper arms', 'chest', 'back']:
        return 2  # medium
    else:
        return 3  # hard

df['difficulty'] = df.apply(assign_difficulty, axis=1)
print("\nDifficulty levels assigned:")
print(df['difficulty'].value_counts())

# ---------- Step 3: Map exercises to plan types ----------
def map_to_plan(row):
    if row['difficulty'] == 1:
        return "full_body_circuit"
    elif row['difficulty'] == 2:
        return "upper_lower_split"
    else:
        return "push_pull_legs"

df['plan_type'] = df.apply(map_to_plan, axis=1)
print("\nPlan types added:")
print(df['plan_type'].value_counts())

# ---------- Step 4: Generate synthetic user profiles ----------
n = 500
user_profiles = pd.DataFrame({
    'sex': np.random.choice(['male','female'], n),
    'experience': np.random.choice(['beginner','intermediate','advanced'], n),
    'goal': np.random.choice(['lose_weight','build_muscle','maintain'], n),
    'equipment': np.random.choice(['bodyweight','dumbbell','barbell','machine'], n),
    'days_per_week': np.random.choice([2,3,4,5,6], n),
    'session_minutes': np.random.choice([20,30,40,50,60,75], n),
})

# Assign plan type to users (rule-based)
def assign_plan(user):
    if user['goal'] == 'lose_weight' or user['experience'] == 'beginner':
        return 'full_body_circuit'
    elif user['goal'] == 'build_muscle' and user['experience'] == 'intermediate':
        return 'upper_lower_split'
    else:
        return 'push_pull_legs'

user_profiles['plan_type'] = user_profiles.apply(assign_plan, axis=1)

# ---------- Step 5: Train ML model ----------
X = user_profiles[['sex','experience','goal','equipment','days_per_week','session_minutes']]
y = user_profiles['plan_type']

X_enc = pd.get_dummies(X)  # one-hot encode categorical columns

X_train, X_test, y_train, y_test = train_test_split(X_enc, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("\nClassification report:")
print(classification_report(y_test, y_pred))

# ---------- Step 6: Save model ----------
joblib.dump({'model': clf, 'columns': X_enc.columns.tolist()}, 'model.joblib')
print("\nModel saved as 'model.joblib'!")
