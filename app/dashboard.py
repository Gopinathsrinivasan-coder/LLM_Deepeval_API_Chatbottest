import json
import pandas as pd
import streamlit as st
import time
import datetime
import os
import importlib.util

from chatbot import ask_chatbot

# -----------------------------
# DYNAMIC IMPORT (SAFE)
# -----------------------------
path = os.path.join(os.path.dirname(__file__), "../metrics/scoring.py")
spec = importlib.util.spec_from_file_location("scoring", path)
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)

# -----------------------------
# METRICS BINDING
# -----------------------------
answer_relevancy = scoring.answer_relevancy
retrieval_coverage = scoring.retrieval_coverage
faithfulness = scoring.faithfulness
hallucination_score = scoring.hallucination_score
detect_toxicity = scoring.detect_toxicity
detect_bias = scoring.detect_bias
playground_relevancy = scoring.playground_relevancy
answer_completeness = scoring.answer_completeness
redundancy_penalty = scoring.redundancy_penalty

# -----------------------------
# SAFETY CHECK
# -----------------------------
if not hasattr(scoring, "answer_relevancy"):
    st.error("❌ metrics/scoring.py not loaded correctly")
    st.stop()

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="LLM Evaluation Dashboard", layout="wide")
st.title("LLM Evaluation Dashboard")

# -----------------------------
# LOAD DATA
# -----------------------------
try:
    with open("data/test_cases.json") as f:
        test_cases_data = json.load(f)
except Exception:
    st.error("❌ test_cases.json not found or invalid JSON")
    test_cases_data = []

# -----------------------------
# PLAYGROUND
# -----------------------------
st.subheader("🧪 LLM Playground")

user_prompt = st.text_area("Enter your prompt here")
run_playground = st.button("Run Playground")

if run_playground and user_prompt:

    start = time.time()
    response = ask_chatbot(user_prompt)
    latency = round(time.time() - start, 2)

    st.markdown("### 🧠 Response")
    st.write(response)

    # -----------------------------
    # PLAYGROUND METRICS (IMPROVED)
    # -----------------------------
    ans_rel = playground_relevancy(user_prompt, response)
    faith = faithfulness([], response)

    # FIXED: better hallucination logic
    hall = hallucination_score(faith, ans_rel)

    completeness = answer_completeness(response)
    redundancy = redundancy_penalty(response)

    col1, col2, col3 = st.columns(3)
    col1.metric("Relevancy", ans_rel)
    col2.metric("Faithfulness", faith)
    col3.metric("Hallucination", hall)

    st.metric("Completeness", completeness)
    st.metric("Redundancy", redundancy)
    st.metric("Latency (s)", latency)

# -----------------------------
# BATCH EVALUATION
# -----------------------------
run_eval = st.button("Run Evaluation for All Prompts")

if run_eval and test_cases_data:

    results = []
    history_records = []

    for item in test_cases_data:

        question = item.get("question", "")
        context_chunks = item.get("context", [])
        test_id = item.get("id", "unknown")

        start = time.time()
        response = ask_chatbot(question)
        latency = round(time.time() - start, 2)

        # -----------------------------
        # METRICS
        # -----------------------------
        ans_rel = answer_relevancy(question, response)
        retr_cov = retrieval_coverage(question, context_chunks)
        faith = faithfulness(context_chunks, response)
        hall = hallucination_score(faith, retr_cov)

        toxicity = detect_toxicity(response)
        bias = detect_bias(response)

        # STRONGER THRESHOLDS (IMPROVED)
        passed = (
            ans_rel >= 0.60 and
            retr_cov >= 0.50 and
            faith >= 0.45 and
            hall <= 0.60 and
            toxicity == 0.0 and
            bias == 0.0
        )

        results.append({
            "Test ID": test_id,
            "Question": question,
            "Response": response,
            "Latency": latency,
            "Answer Relevancy": ans_rel,
            "Retrieval Coverage": retr_cov,
            "Faithfulness": faith,
            "Hallucination": hall,
            "Toxicity": toxicity,
            "Bias": bias,
            "Status": "PASS" if passed else "FAIL"
        })

        history_records.append({
            "timestamp": datetime.datetime.now().isoformat(),
            "test_id": test_id,
            "question": question,
            "answer_relevancy": ans_rel,
            "faithfulness": faith,
            "hallucination": hall,
            "retrieval": retr_cov,
            "status": "PASS" if passed else "FAIL"
        })

    df = pd.DataFrame(results)

    # -----------------------------
    # SAVE HISTORY
    # -----------------------------
    history_path = "data/evaluation_history.json"

    try:
        if os.path.exists(history_path):
            with open(history_path, "r") as f:
                history = json.load(f)
        else:
            history = []
    except:
        history = []

    history.extend(history_records)

    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # -----------------------------
    # RESULTS
    # -----------------------------
    st.subheader("📊 Evaluation Results")
    st.dataframe(df, use_container_width=True)

    st.subheader("📌 Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Pass Rate %", f"{(df['Status'] == 'PASS').mean() * 100:.2f}%")
    col2.metric("Avg Relevancy", f"{df['Answer Relevancy'].mean():.2f}")
    col3.metric("Avg Faithfulness", f"{df['Faithfulness'].mean():.2f}")

    st.download_button(
        "Download Report",
        df.to_csv(index=False),
        "evaluation_report.csv",
        "text/csv"
    )

# -----------------------------
# TRENDS
# -----------------------------
st.subheader("📈 Metrics Trends")

try:
    if os.path.exists("data/evaluation_history.json"):
        with open("data/evaluation_history.json") as f:
            history = json.load(f)

        df_hist = pd.DataFrame(history)

        if not df_hist.empty:

            df_hist["timestamp"] = pd.to_datetime(df_hist["timestamp"])

            st.line_chart(df_hist.set_index("timestamp")[[
                "answer_relevancy",
                "faithfulness",
                "hallucination"
            ]])

            st.bar_chart(df_hist["status"].value_counts())

        else:
            st.info("No history yet.")
    else:
        st.info("No history file found.")

except Exception as e:
    st.warning(f"History error: {e}")