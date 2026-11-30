
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# PAGE CONFIG
st.set_page_config(
    page_title="GradePilot AI",
    page_icon="🎓",
    layout="wide"
)

# DARK THEME CSS
st.markdown("""
<style>
.stApp {
    background-color: #000000;
    color: #ffffff;
}

header[data-testid="stHeader"] {
    background-color: #000000;
}

section[data-testid="stSidebar"] {
    background-color: #111111;
}

.main-title {
    text-align: center;
    color: #00bfff;
    font-size: 42px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #cccccc;
    font-size: 18px;
}

h1, h2, h3, h4, p, label, li {
    color: #ffffff !important;
}

div[data-testid="stMetric"] {
    background-color: #151515;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #333333;
}

div[data-testid="stMetricValue"] {
    color: #00bfff;
}

.stButton > button {
    background-color: #0077cc;
    color: white;
    border-radius: 10px;
    border: none;
}

.stButton > button:hover {
    background-color: #005fa3;
    color: white;
}

.result-card {
    background: linear-gradient(135deg, #101010, #003366);
    border: 1px solid #00bfff;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    color: white;
}

.result-number {
    font-size: 42px;
    font-weight: bold;
    color: #00bfff;
}

.stTabs [data-baseweb="tab"] {
    color: white;
}

.stTabs [aria-selected="true"] {
    color: #00bfff !important;
}

hr {
    border-color: #333333;
}
</style>
""", unsafe_allow_html=True)

# LOAD DATA
@st.cache_data
def load_data():
    return pd.read_csv("student-mat.csv", sep=";")

# TRAIN MODEL
@st.cache_resource
def train_model():
    df = load_data()
    X = df[["studytime", "absences", "G1", "G2"]]
    y = df["G3"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    return model, df, mae, r2, y_test, pred

try:
    model, data, mae, r2, y_test, predictions = train_model()
except FileNotFoundError:
    st.error("student-mat.csv not found. Keep it beside app.py.")
    st.stop()
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

# HEADER
st.markdown(
    '<div class="main-title">🎓 GradePilot AI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Smart Student Exam Score Estimator & Improvement Study Planner</div>',
    unsafe_allow_html=True
)
st.markdown(
    "<center>Predict • Analyse • Improve • Achieve</center>",
    unsafe_allow_html=True
)

st.divider()

# DASHBOARD
st.subheader("📊 Project Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Students", len(data))
c2.metric("Average Grade", f"{data.G3.mean():.2f}/20")
c3.metric("MAE", f"{mae:.2f}")
c4.metric("R² Score", f"{r2:.2f}")

st.divider()

# TABS
home, predictor, planner, insights = st.tabs([
    "🏠 Home",
    "🎯 Score Predictor",
    "📚 Improvement Study Planner",
    "📈 Data Insights"
])

# HOME
with home:
    st.header("Welcome to GradePilot AI")

    st.write("""
    GradePilot AI is a machine learning-based student
    performance prediction system. It analyses study time,
    absences and previous grades to estimate final grades.
    """)

    c1, c2 = st.columns(2)
    c1.info("🎯 Score Prediction\n\nEstimate a student's final examination grade.")
    c1.info("📚 Improvement Planner\n\nGet a personalised weekly learning timetable.")
    c2.info("📈 Data Insights\n\nExplore student performance through graphs.")
    c2.info("🤖 Machine Learning\n\nUses Linear Regression for grade prediction.")

    st.subheader("Project Objective")
    st.write("Help students understand their performance and identify ways to improve their learning.")

# SCORE PREDICTOR
with predictor:
    st.header("🎯 Student Score Prediction")

    c1, c2 = st.columns(2)

    with c1:
        studytime = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Less than 2 hours",
                2: "2 to 5 hours",
                3: "5 to 10 hours",
                4: "More than 10 hours"
            }[x]
        )
        absences = st.number_input("Absences", 0, 100, 2)

    with c2:
        G1 = st.number_input("First Period Grade (G1)", 0, 20, 12)
        G2 = st.number_input("Second Period Grade (G2)", 0, 20, 14)

    if st.button("🚀 Predict Final Grade", use_container_width=True):
        inputs = pd.DataFrame(
            [[studytime, absences, G1, G2]],
            columns=["studytime", "absences", "G1", "G2"]
        )

        result = float(np.clip(model.predict(inputs)[0], 0, 20))

        st.session_state.update({
            "prediction": result,
            "studytime": studytime,
            "absences": absences,
            "G1": G1,
            "G2": G2
        })

    if "prediction" in st.session_state:
        result = st.session_state["prediction"]

        st.markdown(f"""
        <div class="result-card">
            <h2>🎯 Estimated Final Grade</h2>
            <div class="result-number">{result:.2f} / 20</div>
            <p>Your estimated mathematics final grade</p>
        </div>
        """, unsafe_allow_html=True)

        if result < 10:
            st.warning("Focus on basic concepts and regular practice.")
        elif result < 14:
            st.info("Improve your performance through consistent revision.")
        elif result < 17:
            st.success("Good progress! Practise more challenging questions.")
        else:
            st.success("Excellent prediction! Continue your learning routine.")

        st.caption("This is an estimate, not a guaranteed examination result.")

# IMPROVEMENT STUDY PLANNER
with planner:
    st.header("📚 Personalised Improvement Study Planner")

    if "prediction" not in st.session_state:
        st.info("First predict your grade in the Score Predictor tab.")
    else:
        p = st.session_state["prediction"]
        g1 = st.session_state["G1"]
        g2 = st.session_state["G2"]
        hours = st.session_state["studytime"]
        absences = st.session_state["absences"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Grade", f"{p:.2f}/20")
        c2.metric("Previous Grade", f"{g2}/20")
        c3.metric("Absences", absences)

        st.subheader("🎯 Improvement Focus")

        if p < 10:
            level = "Foundation Building"
            tasks = [
                "Revise basic concepts",
                "Learn important formulas",
                "Solve simple exercises",
                "Clear doubts with teachers"
            ]
        elif p < 14:
            level = "Skill Development"
            tasks = [
                "Practise textbook exercises",
                "Revise weak topics",
                "Review previous mistakes",
                "Solve additional questions"
            ]
        elif p < 17:
            level = "Performance Improvement"
            tasks = [
                "Practise application questions",
                "Improve calculation accuracy",
                "Revise difficult chapters",
                "Attempt timed exercises"
            ]
        else:
            level = "Advanced Practice"
            tasks = [
                "Solve challenging problems",
                "Practise mixed questions",
                "Improve speed and accuracy",
                "Revise important formulas"
            ]

        st.success(f"Learning Level: {level}")

        for task in tasks:
            st.markdown(f"- {task}")

        st.subheader("🔍 Learning Analysis")

        if g2 < g1:
            st.warning("Recent grades decreased. Give extra attention to recent topics.")
        elif g2 > g1:
            st.success("Your grades improved. Continue your revision routine.")
        else:
            st.info("Your grades remained unchanged. Focus on regular practice.")

        if absences >= 5:
            st.warning("Review lessons and notes missed during absences.")

        if hours <= 2:
            st.info("Build a regular study habit with short focused sessions.")

        st.subheader("🗓️ Weekly Improvement Timetable")

        plan = pd.DataFrame({
            "Day": [
                "Monday", "Tuesday", "Wednesday", "Thursday",
                "Friday", "Saturday", "Sunday"
            ],
            "Activity": [
                "Revise basic concepts and formulas",
                "Solve textbook exercises",
                "Practise difficult topics",
                "Review mistakes and correct them",
                "Attempt a practice test",
                "Revise the week's topics",
                "Light revision and prepare for next week"
            ],
            "Duration": [
                "40 min", "40 min", "40 min", "40 min",
                "40 min", "45 min", "20 min"
            ]
        })

        st.dataframe(plan, use_container_width=True, hide_index=True)

        st.subheader("✅ Daily Learning Checklist")

        for task in [
            "Understand today's topic",
            "Practise mathematics problems",
            "Revise important formulas",
            "Correct mistakes",
            "Review previous lessons"
        ]:
            st.checkbox(task, key=f"check_{task}")

        st.success("Follow this timetable consistently to strengthen your learning.")

# DATA INSIGHTS
with insights:
    st.header("📈 Student Data Insights")

    st.subheader("1. Final Grade Distribution")
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("#111111")
    ax.set_facecolor("#111111")
    ax.hist(data["G3"], bins=15, edgecolor="white")
    ax.set_xlabel("Final Grade", color="white")
    ax.set_ylabel("Number of Students", color="white")
    ax.set_title("Final Grade Distribution", color="white")
    ax.tick_params(colors="white")
    ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("2. Study Time vs Average Grade")
    avg = data.groupby("studytime")["G3"].mean()
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("#111111")
    ax.set_facecolor("#111111")
    ax.bar(avg.index, avg.values, edgecolor="white")
    ax.set_xlabel("Study Time Category", color="white")
    ax.set_ylabel("Average Grade", color="white")
    ax.set_title("Study Time vs Final Grade", color="white")
    ax.set_xticks([1, 2, 3, 4])
    ax.tick_params(colors="white")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("3. Previous Grades vs Final Grade")
    grades = data[["G1", "G2", "G3"]].mean()
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("#111111")
    ax.set_facecolor("#111111")
    ax.bar(["G1", "G2", "G3"], grades.values, edgecolor="white")
    ax.set_ylim(0, 20)
    ax.set_ylabel("Average Grade", color="white")
    ax.set_title("Average Student Grades", color="white")
    ax.tick_params(colors="white")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("4. Linear Regression: Actual vs Predicted")
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#111111")
    ax.set_facecolor("#111111")
    ax.scatter(y_test, predictions, alpha=0.7, label="Predictions")
    ax.plot([0, 20], [0, 20], "r--", label="Perfect Prediction")
    ax.set_xlabel("Actual Grade", color="white")
    ax.set_ylabel("Predicted Grade", color="white")
    ax.set_title("Actual vs Predicted Grades", color="white")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#222222", labelcolor="white")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

    st.info(f"MAE: {mae:.2f} | R² Score: {r2:.2f}")

    st.subheader("5. Dataset Preview")
    st.dataframe(data.head(10), use_container_width=True)

    st.write(f"Dataset: {data.shape[0]} rows and {data.shape[1]} columns.")

# FOOTER
st.divider()
st.markdown(
    "<center>🎓 GradePilot AI | Powered by Python, Streamlit and Machine Learning</center>",
    unsafe_allow_html=True
)
