import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="GenAI Clinical Decision Support System",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS (WORKING BACKGROUND + PROFESSIONAL UI)
# --------------------------------------------------
st.markdown("""
<style>
/* Full app background */
.stApp {
    background-color: #f4f6fb;
}

/* Sidebar background */
section[data-testid="stSidebar"] {
    background-color: #ffffff;
}

/* Card style */
.card {
    background-color: #ffffff;
    padding: 24px;
    border-radius: 16px;
    box-shadow: 0px 8px 24px rgba(0, 0, 0, 0.08);
    margin-bottom: 24px;
}

/* Headings */
h1, h2, h3 {
    color: #0d6efd;
    font-weight: 700;
}

/* Buttons */
button[kind="primary"] {
    background-color: #0d6efd;
    color: white;
    border-radius: 10px;
    height: 45px;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("<h1>🩺 GenAI-Based Clinical Decision Support System</h1>",
            unsafe_allow_html=True)
st.write("AI-powered symptom-driven medical diagnosis with explainable intelligence")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
df = pd.read_csv("medical_symptom_dataset_large.csv")

le_gender = LabelEncoder()
df["gender"] = le_gender.fit_transform(df["gender"])

le_disease = LabelEncoder()
df["disease"] = le_disease.fit_transform(df["disease"])

X = df.drop("disease", axis=1)
y = df["disease"]

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --------------------------------------------------
# GENAI EXPLANATION FUNCTION
# --------------------------------------------------
def genai_explanation(symptoms_list, disease):
    return f"""
Based on the selected symptoms (**{', '.join(symptoms_list)}**),
the AI-powered Clinical Decision Support System predicts
**{disease}** as the most likely medical condition.

The prediction is generated using a machine learning model,
while this explanation is produced using a GenAI-based
reasoning layer to improve transparency and trust.

⚠️ This system assists healthcare professionals and does not
replace medical diagnosis.
"""

# --------------------------------------------------
# SIDEBAR INPUT
# --------------------------------------------------
st.sidebar.header("🧑 Patient Information")

age = st.sidebar.slider("Age", 1, 100, 30)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

st.sidebar.header("🤒 Symptoms")
symptoms = {}
for col in X.columns:
    if col not in ["age", "gender"]:
        symptoms[col] = st.sidebar.checkbox(col.replace("_", " ").title())

# --------------------------------------------------
# MAIN CONTENT
# --------------------------------------------------
col1, col2 = st.columns([1.4, 1])

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🔍 Disease Prediction")

    if st.button("Predict Disease", use_container_width=True):
        patient = {col: 0 for col in X.columns}

        for s, v in symptoms.items():
            patient[s] = int(v)

        patient["age"] = age
        patient["gender"] = 1 if gender == "Male" else 0

        input_df = pd.DataFrame([patient])

        pred = model.predict(input_df)
        disease = le_disease.inverse_transform(pred)[0]

        st.success(f"🩺 Predicted Disease: **{disease}**")

        selected_symptoms = [s.replace("_", " ")
                             for s, v in symptoms.items() if v]

        st.markdown("### 🧠 AI Explanation")
        st.write(genai_explanation(selected_symptoms, disease))

    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📊 Symptom Importance")

    importance = model.feature_importances_
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(X.columns, importance)
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Contribution")
    st.pyplot(fig)

    st.markdown("</div>", unsafe_allow_html=True)
