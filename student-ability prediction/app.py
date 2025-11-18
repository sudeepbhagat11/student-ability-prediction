import streamlit as st
import numpy as np
import pandas as pd
import torch

from policy import Policy
from train import recommend


# ------------------------------
# Load Model
# ------------------------------
@st.cache_resource
def load_model(model_path="policy_realistic_improved.pt"):
    model = Policy(
        n_tests=18,
        n_scores=6,
        hidden_size=96,
        n_classes=2,
        dropout=0.3
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


# ------------------------------
# UI Setup
# ------------------------------
st.set_page_config(page_title="Adaptive Testing System", layout="wide")

st.title("🎓 Adaptive Testing System (RL-Based)")
st.write("This web app uses a **Reinforcement Learning** model to adaptively select the most informative questions for a student and predict performance.")


# ------------------------------
# Load Model
# ------------------------------
model = load_model()


# ------------------------------
# User Input Section
# ------------------------------
st.header("📥 Enter Student Data")

st.write("Enter scores for 18 questions (0 to 5).")

input_cols = st.columns(6)
student_answers = []

for i in range(18):
    with input_cols[i % 6]:
        val = st.number_input(f"Q{i+1}", min_value=0, max_value=5, value=0, step=1)
        student_answers.append(val)


student_array = np.array(student_answers).astype(np.float32).reshape(1, -1)


# ------------------------------
# Predict Button
# ------------------------------
if st.button("🔍 Run Adaptive Test"):
    st.subheader("🧠 Model Processing…")

    # Run RL model
    seq, pred = recommend(model, student_array, steps=6)

    st.success("Done!")

    # ------------------------------
    # Show Results
    # ------------------------------
    st.header("📊 Results")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📝 Recommended Question Sequence")
        st.write(seq[0])

    with col2:
        st.subheader("🎯 Predicted Performance")
        label = "High Performer (1)" if pred[0] == 1 else "Low Performer (0)"
        st.write(f"**Prediction:** {label}")

    # ------------------------------
    # Display student answers
    # ------------------------------
    st.header("📘 Input Data Review")
    df = pd.DataFrame({"Question": [f"Q{i+1}" for i in range(18)], "Score": student_answers})
    st.table(df)

else:
    st.info("Fill the scores and click **Run Adaptive Test**.")



st.markdown("---")
st.write("Made with ❤️ using **Reinforcement Learning (Actor–Critic)** & **Streamlit**.")
