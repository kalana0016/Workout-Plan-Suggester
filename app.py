import streamlit as st
import pandas as pd
import joblib

st.title("Workout Plan Suggesting System")

# ---------- Load model ----------
model_data = joblib.load("model.joblib")
clf = model_data['model']
model_cols = model_data['columns']

# ---------- Load exercises dataset ----------
df_ex = pd.read_csv("exercises.csv")

# ---------- Map exercises to muscle groups ----------
muscle_mapping = {
    'chest': ['chest'],
    'biceps': ['biceps'],
    'triceps': ['triceps'],
    'lats': ['lats', 'back'],
    'legs': ['upper legs', 'lower legs', 'glutes'],
    'shoulders': ['shoulders', 'delts']
}

def map_to_muscle_group(row):
    for muscle, keywords in muscle_mapping.items():
        if row['target'] in keywords or row['bodyPart'] in keywords:
            return muscle
    return 'other'

df_ex['muscle_group'] = df_ex.apply(map_to_muscle_group, axis=1)

# ---------- Collect user input ----------
sex = st.selectbox("Sex", ["male", "female"])
experience = st.selectbox("Experience", ["beginner","intermediate","advanced"])
goal = st.selectbox("Goal", ["lose_weight","build_muscle","maintain"])
equipment = st.selectbox("Equipment", ["bodyweight","dumbbell","barbell","machine"])

# Dumbbell weight if dumbbell selected
dumbbell_weight = 0
if equipment == "dumbbell":
    dumbbell_weight = st.slider("Select dumbbell weight (kg)", 2, 50, 10)

days_per_week = st.slider("Days per week", 2, 6, 3)
session_minutes = st.slider("Session length (minutes)", 20, 90, 40)

muscle_group = st.selectbox("Target Muscle Group", 
                            ['chest','biceps','triceps','lats','legs','shoulders'])

# ---------- Predict Plan Type ----------
if st.button("Suggest Workout Plan"):
    # Create user DataFrame for model
    user_df = pd.DataFrame([{
        'sex': sex,
        'experience': experience,
        'goal': goal,
        'equipment': equipment,
        'days_per_week': days_per_week,
        'session_minutes': session_minutes
    }])
    
    # One-hot encode user input
    user_enc = pd.get_dummies(user_df)
    for col in model_cols:
        if col not in user_enc:
            user_enc[col] = 0
    user_enc = user_enc[model_cols]

    # Predict plan type
    plan_type = clf.predict(user_enc)[0]
    st.success(f"Suggested Plan Type: {plan_type}")

    # ---------- Filter exercises ----------
    exercises_filtered = df_ex[(df_ex['muscle_group'] == muscle_group)]

    # Optional: filter by equipment
    if equipment != "bodyweight":
        exercises_filtered = exercises_filtered[exercises_filtered['equipment'] == equipment]

    # Show top 10 exercises
    st.markdown("### Suggested Exercises:")
    for idx, row in exercises_filtered.head(10).iterrows():
        st.write(f"- {row['name']} ({row['bodyPart']}, difficulty: {row.get('difficulty','N/A')})")
        if equipment == "dumbbell":
            st.write(f"  - Use dumbbell: {dumbbell_weight} kg")
