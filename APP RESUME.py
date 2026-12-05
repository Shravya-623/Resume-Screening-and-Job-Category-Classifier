#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().run_cell_magic('writefile', 'D:\\Resume-Screening-and-Job-Category-Classifier\\app\\app.py', '\nimport streamlit as st\nimport joblib\nimport re\n\nst.set_page_config(\n    page_title="Resume Screening",\n    page_icon="📄"\n)\n\nst.title("📄 Resume Screening and Job Category Classifier")\n\nst.write("Enter your resume text and I will predict the suitable job category.")\n\n@st.cache_resource\ndef load_files():\n    model = joblib.load("resume_model.pkl")\n    tfidf = joblib.load("tfidf_vectorizer.pkl")\n    return model, tfidf\n\nmodel, tfidf = load_files()\n\n\ndef clean_text(text):\n    text = str(text).lower()\n    text = re.sub(r"http\\S+|www\\S+", " ", text)\n    text = re.sub(r"\\S+@\\S+", " ", text)\n    text = re.sub(r"[^a-z\\s]", " ", text)\n    text = re.sub(r"\\s+", " ", text).strip()\n    return text\n\n\nresume = st.text_area(\n    "Your Resume",\n    placeholder="Paste your resume details here..."\n)\n\nif st.button("Predict Job Category"):\n\n    if resume.strip() == "":\n        st.warning("Please enter your resume first.")\n\n    else:\n        cleaned = clean_text(resume)\n\n        vec = tfidf.transform([cleaned])\n\n        category = str(model.predict(vec)[0])\n\n        st.success(f"Predicted Job Category: 💼 {category}")\n')


# In[ ]:




