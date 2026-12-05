#!/usr/bin/env python
# coding: utf-8

# In[5]:


get_ipython().run_cell_magic('writefile', 'D:\\Resume-Screening-and-Job-Category-Classifier\\app_demo1\\app.py', 'import streamlit as st\nimport joblib\nimport re\n\nst.set_page_config(page_title="Emotion Detector",page_icon="😊")\nst.title("😊 Emotion Detector")\nst.write("Type a sentence and I will tell you the emotion.")\n\n@st.cache_resource\ndef load_files():\n    model = joblib.load("emotion_model.pkl")\n    tfidf = joblib.load("tfidf.pkl")\n    return model, tfidf\n\nmodel, tfidf = load_files()\n\n\ndef clean_text(text):\n    text = str(text).lower()\n    text = re.sub(r"http\\S+", " ", text)\n    text = re.sub(r"[^a-z\\s]", " ", text)\n    text = re.sub(r"\\s+", " ", text).strip()\n    return text\n\nEMOJI = {\n    "joy": "😊",\n    "sadness": "😢",\n    "anger": "😡",\n    "fear": "😨",\n    "love": "❤️",\n    "surprise": "😲"\n}\n\nsentence = st.text_area("Your sentence",placeholder="e.g. I am so happy, I passed my exam!")\n\nif st.button("Detect emotion"):\n    if sentence.strip()=="":\n        st.warning("Please type a sentence first.")\n    else:\n        vec=tfidf.transform([clean_text(sentence)])\n        emotion=str(model.predict(vec)[0])\n        st.success(f"Emotion:{EMOJI.get(emotion, \'\')}{emotion.upper()}")\n')


# In[ ]:




