import streamlit as st
import joblib
import numpy as np

# Load model and preprocessors
model = joblib.load("todo_model.pkl")
vectorizer = joblib.load("task_vectorizer.pkl")
task_type_encoder = joblib.load("task_type_encoder.pkl")
priority_encoder = joblib.load("priority_encoder.pkl")

# Streamlit App Configuration
st.set_page_config(page_title="AI To-Do Task Prioritizer", layout="centered")
st.title("🧠 AI To-Do Task Prioritizer")
st.markdown("Enter your task details below to predict its priority level.")

# Avoid duplicate widget ID errors using unique keys
with st.form(key="todo_form"):
    task_name = st.text_input("📝 Task Name", placeholder="e.g., Finish ML assignment", key="task_name_input")
    task_type = st.selectbox("📌 Task Type", task_type_encoder.classes_, key="task_type_select")
    deadline = st.slider("⏰ Deadline (in hours)", 1, 72, 12, key="deadline_slider")
    submit = st.form_submit_button("Predict Priority")

# Predict when form is submitted
if submit:
    if task_name.strip() == "":
        st.warning("⚠️ Please enter a valid task name.")
    else:
        # Vectorize and encode
        task_vec = vectorizer.transform([task_name])
        task_type_val = task_type_encoder.transform([task_type])[0]
        features = np.hstack([task_vec.toarray(), [[task_type_val, deadline]]])

        # Predict
        prediction = model.predict(features)
        priority = priority_encoder.inverse_transform(prediction)[0]

        # Show result
        st.success(f"🔔 Predicted Priority: **{priority}**")
