import streamlit as st
import pickle
import numpy as np
from utils import clean_text, extract_text_from_pdf
from sklearn.metrics.pairwise import cosine_similarity

# Load model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# Page config
st.set_page_config(page_title="AI Resume Analyzer", layout="centered")

st.title("🤖 AI Resume Screening System")
st.markdown("Upload your resume and get job role prediction + insights")

# ---------- Skill Extraction ----------
def extract_skills(text):
    skills = [
        "python","java","c++","machine learning","deep learning",
        "html","css","javascript","react","node","sql",
        "docker","kubernetes","aws","tensorflow","pandas"
    ]
    
    found = []
    text = text.lower()
    
    for skill in skills:
        if skill in text:
            found.append(skill)
    
    return found

# ---------- File Upload ----------
uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

if uploaded_file is not None:
    text = extract_text_from_pdf(uploaded_file)
    
    if text:
        cleaned = clean_text(text)
        vector = tfidf.transform([cleaned])

        # Prediction
        prediction = model.predict(vector)[0]

        st.subheader("Predicted Job Role:")
        st.success(prediction)

        # ---------- Skill Extraction ----------
        skills = extract_skills(text)
        st.subheader("Extracted Skills:")
        if skills:
            st.write(", ".join(skills))
        else:
            st.write("No known skills detected")

        # ---------- Job Description Matching ----------
        st.subheader("Job Description Matching")
        job_desc = st.text_area("Paste Job Description Here")

        if job_desc:
            jd_clean = clean_text(job_desc)
            jd_vector = tfidf.transform([jd_clean])
            
            similarity = cosine_similarity(vector, jd_vector)[0][0]
            
            st.subheader("Match Score:")
            st.success(f"{similarity*100:.2f}% match")

    else:
        st.error("Could not extract text from PDF.")