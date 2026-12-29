import cv2
import mediapipe as mp
import streamlit as st
import numpy as np
import os
import csv
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

# Load .env FIRST so API key is available
load_dotenv()

# ===========================================================
# API KEY
# ===========================================================
API_KEY = os.getenv("GOOGLE_API_KEY", "")

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader

# ===========================================================
# MEDIAPIPE SETUP — must be at top, outside tabs
# ===========================================================
try:
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    pose    = mp_pose.Pose()
except AttributeError:
    st.error("MediaPipe version issue. Run: pip install mediapipe==0.10.9")
    st.stop()

# ===========================================================
# CSV HELPERS — simple file-based storage (no database needed)
# ===========================================================
WORKOUT_LOG_FILE = "workout_log.csv"
CHAT_LOG_FILE    = "chat_log.csv"

def init_workout_log():
    if not os.path.exists(WORKOUT_LOG_FILE):
        with open(WORKOUT_LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["date", "left_reps", "right_reps", "total_reps", "performance_score"])

def save_workout_session(left_reps, right_reps, score):
    init_workout_log()
    with open(WORKOUT_LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            left_reps, right_reps,
            left_reps + right_reps,
            score
        ])

def load_workout_log():
    init_workout_log()
    return pd.read_csv(WORKOUT_LOG_FILE)

def init_chat_log():
    if not os.path.exists(CHAT_LOG_FILE):
        with open(CHAT_LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["date", "question"])

def save_chat_query(question):
    init_chat_log()
    with open(CHAT_LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), question])

def load_chat_log():
    init_chat_log()
    return pd.read_csv(CHAT_LOG_FILE)

# ===========================================================
# ANGLE CALCULATION
# ===========================================================
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle   = np.abs(radians * 180.0 / np.pi)
    if angle > 180:
        angle = 360 - angle
    return angle

# ===========================================================
# IMPROVED PERFORMANCE SCORE
# ----------------------------------------------------------
# WHY THE OLD SCORE WAS WRONG:
#   Old formula: score = ((180 - current_angle) / 180) * 100
#   This measured the elbow angle in a SINGLE FRAME.
#   When your arms were fully extended (resting position between
#   reps), angle = 180, so score = 0%. That's why you got 26%.
#   The arm spends most time near 180 degrees, not curled.
#
# NEW SCORE — 3 meaningful components:
#
#   1. SYMMETRY (40%) — how balanced are your two arms?
#      Both arms same reps → 100%. Big difference → lower.
#      Formula: 100 - (|left-right| / max(left,right)) * 100
#
#   2. COMPLETION (40%) — did you hit your rep target?
#      Completed all target reps for both arms → 100%.
#      Formula: (total_done / total_target) * 100
#
#   3. VOLUME BONUS (20%) — rewards doing more work overall
#      Starts at 60, goes up 2 points per rep, caps at 100.
#      Formula: min(60 + total_reps * 2, 100)
#
# Final = weighted average of all 3. Much more meaningful!
# ===========================================================
def calculate_performance_score(left_reps, right_reps, target_reps):
    total = left_reps + right_reps
    if total == 0:
        return 0

    # 1. Symmetry score
    max_reps       = max(left_reps, right_reps)
    diff           = abs(left_reps - right_reps)
    symmetry_score = 100 - (diff / max_reps * 100)

    # 2. Completion score
    target_total     = target_reps * 2   # both arms
    completion_score = min((total / target_total) * 100, 100)

    # 3. Volume bonus
    volume_score = min(60 + total * 2, 100)

    # Weighted final score
    final = int(
        (symmetry_score  * 0.40) +
        (completion_score * 0.40) +
        (volume_score     * 0.20)
    )
    return max(0, min(100, final))

# ===========================================================
# BMI CALCULATOR
# ----------------------------------------------------------
# BMI = weight(kg) / height(m)^2
# WHO Categories:
#   < 18.5          → Underweight
#   18.5 to 24.9    → Normal
#   25.0 to 29.9    → Overweight
#   30 and above    → Obese
# ===========================================================
def calculate_bmi(weight_kg, height_cm):
    height_m = height_cm / 100
    bmi      = round(weight_kg / (height_m ** 2), 1)

    if bmi < 18.5:
        category = "Underweight"
        color    = "🔵"
        advice   = (
            "You are underweight. Your body needs more fuel!\n\n"
            "**Diet Tips:**\n"
            "- Eat calorie-dense foods: nuts, peanut butter, avocado\n"
            "- Increase protein: eggs, chicken, paneer, lentils\n"
            "- Add healthy carbs: oats, rice, banana\n"
            "- Eat 5-6 smaller meals throughout the day\n"
            "- Consider a weight-gain protein shake after workouts"
        )
    elif bmi < 25:
        category = "Normal Weight"
        color    = "🟢"
        advice   = (
            "You have a healthy BMI. Keep it up!\n\n"
            "**Diet Tips:**\n"
            "- Maintain balanced meals: protein + carbs + healthy fats\n"
            "- Sample plan: Oats for breakfast, rice + chicken for lunch\n"
            "- Snack on fruits or nuts\n"
            "- Drink 2-3 litres of water daily\n"
            "- Consistency matters more than perfection!"
        )
    elif bmi < 30:
        category = "Overweight"
        color    = "🟡"
        advice   = (
            "You are slightly overweight. Small changes make a big difference!\n\n"
            "**Diet Tips:**\n"
            "- Create a mild calorie deficit (eat ~300 cal less per day)\n"
            "- Prioritize protein to stay full: eggs, chicken, tofu\n"
            "- Cut processed sugar and fried food\n"
            "- Fill half your plate with vegetables\n"
            "- Avoid late night eating"
        )
    else:
        category = "Obese"
        color    = "🔴"
        advice   = (
            "Your BMI is in the obese range. Please consult a doctor.\n\n"
            "**General Tips:**\n"
            "- Start with small diet changes, not drastic ones\n"
            "- Focus on high protein, low calorie foods\n"
            "- Drink water before meals to reduce appetite\n"
            "- Avoid sugary drinks — replace with water or green tea\n"
            "- Begin light exercise like walking 30 min/day"
        )

    return bmi, category, color, advice

# ===========================================================
# TABS
# ===========================================================
tab1, tab2, tab3 = st.tabs(["🏋 Workout", "🍽 Chatbot & BMI", "📊 Progress"])

# ===============================================================
# TAB 1 — WORKOUT TRAINER
# ===============================================================
with tab1:
    st.title("AI Gym Trainer — Bicep Curl Counter")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        user_name   = st.text_input("Your Name", value="Athlete")
    with col2:
        target_reps = st.number_input("Target Reps (per arm)", min_value=1, max_value=100, value=10)

    st.markdown("---")
    run          = st.checkbox("▶ Start Camera")
    FRAME_WINDOW = st.image([])

    stat1, stat2, stat3, stat4 = st.columns(4)
    left_stat    = stat1.empty()
    right_stat   = stat2.empty()
    score_stat   = stat3.empty()
    feedback_box = stat4.empty()

    # Session state — keeps values alive when Streamlit reruns
    if "left_counter"  not in st.session_state: st.session_state.left_counter  = 0
    if "right_counter" not in st.session_state: st.session_state.right_counter = 0
    if "left_stage"    not in st.session_state: st.session_state.left_stage    = None
    if "right_stage"   not in st.session_state: st.session_state.right_stage   = None

    # Show values even when camera is off
    if not run:
        left_stat.metric("Left Reps 💪",   st.session_state.left_counter)
        right_stat.metric("Right Reps 💪", st.session_state.right_counter)
        score_now = calculate_performance_score(
            st.session_state.left_counter,
            st.session_state.right_counter,
            target_reps
        )
        score_stat.metric("Performance 🎯", f"{score_now}%")
        if st.session_state.left_counter > 0 or st.session_state.right_counter > 0:
            feedback_box.success("Camera off. Save session below!")
        else:
            feedback_box.info("Start camera to begin workout.")

    # Camera loop
    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if not ret:
            st.warning("Camera not working — check your webcam.")
            break

        image   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)

        feedback = "Waiting for pose..."

        if results.pose_landmarks:
            mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            try:
                lm = results.pose_landmarks.landmark

                # Right arm
                r_shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x, lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                r_elbow    = [lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,    lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                r_wrist    = [lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,    lm[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
                r_angle    = calculate_angle(r_shoulder, r_elbow, r_wrist)

                # Left arm
                l_shoulder = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,  lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                l_elbow    = [lm[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,     lm[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
                l_wrist    = [lm[mp_pose.PoseLandmark.LEFT_WRIST.value].x,     lm[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
                l_angle    = calculate_angle(l_shoulder, l_elbow, l_wrist)

                # Rep counting — RIGHT
                if r_angle > 150:
                    st.session_state.right_stage = "down"
                if r_angle < 50 and st.session_state.right_stage == "down":
                    st.session_state.right_stage = "up"
                    st.session_state.right_counter += 1

                # Rep counting — LEFT
                if l_angle > 150:
                    st.session_state.left_stage = "down"
                if l_angle < 50 and st.session_state.left_stage == "down":
                    st.session_state.left_stage = "up"
                    st.session_state.left_counter += 1

                # Feedback
                avg_angle = (r_angle + l_angle) / 2
                if avg_angle > 150:
                    feedback = "Extend arms fully"
                elif avg_angle < 50:
                    feedback = "Great curl!"
                else:
                    feedback = "Keep moving..."

                if (st.session_state.left_counter  >= target_reps and
                    st.session_state.right_counter >= target_reps):
                    feedback = f"Target {target_reps} reps reached!"

                # Angle overlay
                cv2.putText(image, f'R: {int(r_angle)}deg', (300, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                cv2.putText(image, f'L: {int(l_angle)}deg', (300, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            except Exception as e:
                print("Pose error:", e)

        # Calculate live performance score
        live_score = calculate_performance_score(
            st.session_state.left_counter,
            st.session_state.right_counter,
            target_reps
        )

        # Text on video frame
        cv2.putText(image, f'Right: {st.session_state.right_counter}', (10, 50),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(image, f'Left:  {st.session_state.left_counter}',  (10, 90),  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(image, f'R: {st.session_state.right_stage}',       (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        cv2.putText(image, f'L: {st.session_state.left_stage}',        (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        cv2.putText(image, feedback,                                    (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
        cv2.putText(image, f'Score: {live_score}%',                    (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        FRAME_WINDOW.image(image)

        # Live stat cards
        left_stat.metric("Left Reps 💪",    st.session_state.left_counter,  f"Target: {target_reps}")
        right_stat.metric("Right Reps 💪",  st.session_state.right_counter, f"Target: {target_reps}")
        score_stat.metric("Performance 🎯", f"{live_score}%")
        feedback_box.info(feedback)

    cap.release()

    # ---- Save Session ----
    st.markdown("---")
    st.subheader("💾 Save This Session")
    st.write("Stop the camera first, then click Save.")

    if st.button("💾 Save Workout to History"):
        left  = st.session_state.left_counter
        right = st.session_state.right_counter

        if left == 0 and right == 0:
            st.warning("No reps recorded yet! Do some exercise first.")
        else:
            final_score = calculate_performance_score(left, right, target_reps)
            save_workout_session(left, right, final_score)

            st.session_state.left_counter  = 0
            st.session_state.right_counter = 0
            st.session_state.left_stage    = None
            st.session_state.right_stage   = None

            st.success(f"Saved! {user_name} — L:{left} R:{right} reps | Score: {final_score}%")
            st.info("Check the Progress tab to see your charts!")

# ===============================================================
# TAB 2 — CHATBOT + BMI CALCULATOR
# ===============================================================
with tab2:

    # ===========================================================
    # SECTION A — BMI CALCULATOR
    # ===========================================================
    st.title("⚖ BMI Calculator")
    st.markdown("Enter your details to calculate your BMI and get personalised diet advice.")
    st.markdown("---")

    bmi_col1, bmi_col2 = st.columns(2)
    with bmi_col1:
        weight_kg = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, value=70.0, step=0.5)
    with bmi_col2:
        height_cm = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0, step=0.5)

    if st.button("Calculate BMI"):
        bmi, category, color, advice = calculate_bmi(weight_kg, height_cm)

        # Result display
        r1, r2, r3 = st.columns(3)
        r1.metric("Your BMI",   bmi)
        r2.metric("Category",   f"{color} {category}")
        r3.metric("Healthy Range", "18.5 – 24.9")

        st.markdown("---")
        st.subheader(f"{color} {category} — Diet & Fitness Advice")
        st.markdown(advice)

        # Visual BMI gauge using a simple progress bar
        st.markdown("---")
        st.write("**BMI Scale** (capped display at 40):")
        gauge_val = min(bmi / 40, 1.0)   # normalize to 0-1 for progress bar
        st.progress(gauge_val)
        st.caption(f"Your BMI of {bmi} — Healthy range is 18.5 to 24.9")

    st.markdown("---")
    st.markdown("---")

    # ===========================================================
    # SECTION B — AI DIET CHATBOT
    # ===========================================================
    st.title("🍽 AI Diet Chatbot")
    st.markdown("Ask anything about diet, nutrition, or fitness!")
    st.markdown("---")

    # Load PDF once into session state
    if "text_data" not in st.session_state:
        loader = PyPDFLoader("diet.pdf")
        docs   = loader.load()
        st.session_state.text_data = [doc.page_content for doc in docs]

    # Only create LLM if API key exists — avoids the crash you saw
    if "llm_ready" not in st.session_state:
        if API_KEY:
            try:
                st.session_state.llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=API_KEY,
                    temperature=0.3
                )
                st.session_state.llm_ready = True
            except Exception:
                st.session_state.llm_ready = False
        else:
            st.session_state.llm_ready = False

    if not st.session_state.get("llm_ready", False):
        st.info("Fallback mode — answers from PDF only. Add GOOGLE_API_KEY to your .env for full AI responses.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Show previous messages
    for msg in st.session_state.chat_history:
        role = msg["role"]
        st.chat_message(role).write(msg["content"])

    query = st.chat_input("Ask about diet, nutrition, fitness...")

    if query:
        st.chat_message("user").write(query)
        st.session_state.chat_history.append({"role": "user", "content": query})
        save_chat_query(query)

        # Search PDF for relevant content
        relevant_texts = [
            text for text in st.session_state.text_data
            if any(word in text.lower() for word in query.lower().split())
        ]
        context = "\n".join(relevant_texts[:3]) if relevant_texts else "No specific context found."

        answer = None

        if st.session_state.get("llm_ready", False):
            prompt = f"""You are a helpful AI diet and fitness assistant.
Answer the question using the context below if it is relevant.
If the context does not help, use your general knowledge.
Keep the answer clear, friendly and easy to understand.

Context from diet guide:
{context}

User question: {query}
"""
            try:
                response = st.session_state.llm.invoke(prompt)
                answer   = response.content
            except Exception:
                answer = None

        # Fallback if AI not available or failed
        if not answer:
            if relevant_texts:
                answer = "📄 From the Diet Guide:\n\n" + relevant_texts[0][:500] + "..."
            else:
                answer = "Eat a balanced diet with protein, carbs and healthy fats. Drink 2-4 litres of water daily and stay consistent!"

        st.chat_message("assistant").write(answer)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

# ===============================================================
# TAB 3 — PROGRESS TRACKER
# ===============================================================
with tab3:
    st.title("📊 Weekly Progress Tracker")
    st.markdown("Your workout history and performance over time.")
    st.markdown("---")

    df = load_workout_log()

    if df.empty:
        st.info("No sessions logged yet. Do a workout and click Save Workout to History!")
    else:
        # Summary cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Sessions 🗓",   len(df))
        c2.metric("Total Reps 💪",       int(df["total_reps"].sum()))
        c3.metric("Avg Score 🎯",        f"{round(df['performance_score'].mean(), 1)}%")
        c4.metric("Best Score 🏆",       f"{df['performance_score'].max()}%")

        st.markdown("---")

        st.subheader("📈 Left vs Right Reps Per Session")
        st.line_chart(df[["date", "left_reps", "right_reps"]].set_index("date"))

        st.markdown("---")

        st.subheader("🎯 Performance Score Over Sessions")
        st.line_chart(df[["date", "performance_score"]].set_index("date"))

        st.markdown("---")

        st.subheader("🏋 Total Reps Per Session")
        st.bar_chart(df[["date", "total_reps"]].set_index("date"))

        st.markdown("---")

        st.subheader("📋 Full Session Log")
        st.dataframe(df, use_container_width=True)

        if st.button("🗑 Clear All Workout Logs"):
            os.remove(WORKOUT_LOG_FILE)
            st.success("Logs cleared! Refresh the page.")

    st.markdown("---")
    st.subheader("💬 Chatbot Query History")
    chat_df = load_chat_log()

    if chat_df.empty:
        st.info("No chatbot queries yet.")
    else:
        st.write(f"Total questions asked: **{len(chat_df)}**")
        st.dataframe(chat_df, use_container_width=True)