import streamlit as st
import fitz  # for PDF (PyMuPDF)
import docx  # for DOCX
from sentence_transformers import SentenceTransformer
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression

# Load trained model
with open('trained_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load BERT
bert = SentenceTransformer('all-MiniLM-L6-v2')

# Text extractor
def extract_text(file):
    ext = file.name.split('.')[-1]
    if ext == 'pdf':
        text = ""
        doc = fitz.open(stream=file.read(), filetype="pdf")
        for page in doc:
            text += page.get_text()
        return text
    elif ext == 'docx':
        doc = docx.Document(file)
        return '\n'.join([para.text for para in doc.paragraphs])
    elif ext == 'txt':
        return file.read().decode("utf-8")
    else:
        return "Unsupported file type."

# Streamlit UI
st.title("📄 Resume Screening App")
st.write("Upload a resume and get the predicted job category.")

uploaded_file = st.file_uploader("Choose a file (.pdf, .docx, .txt)", type=["pdf", "docx", "txt"])

if uploaded_file:
    resume_text = extract_text(uploaded_file)
    st.subheader("📑 Extracted Resume Text:")
    st.write(resume_text[:500] + "...")  # Show only first 500 chars

    # Encode and Predict
    if resume_text.strip():
        embedding = bert.encode([resume_text])
        prediction = model.predict(embedding)[0]
        st.success(f"✅ Predicted Job Role: **{prediction}**")
