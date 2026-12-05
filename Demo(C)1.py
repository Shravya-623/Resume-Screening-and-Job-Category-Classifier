#!/usr/bin/env python
# coding: utf-8

# ##Step 1-Understand the problem
# | Question | Answer |
# |---|---|
# |Target (What we predict) | the **emotion** of the sentences |
# |Task | **Classification** - 6 categories (multi-class) |
# |Features | (clues) the words in the sentence |
# |Measure | **F1 score** (macro avrerage - every emotion couts equally) |
# |User | a support team that wants to spot angry or sad customer message |

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")


# In[3]:


train=pd.read_csv("C:\\Users\\Dell\\Downloads\\training.csv")
val=pd.read_csv("C:\\Users\\Dell\\Downloads\\validation.csv")
test=pd.read_csv("C:\\Users\\Dell\\Downloads\\test.csv")


# In[4]:


df=pd.concat([train,val],ignore_index=True)
print("Learning rows:",df.shape,"Test rows:",test.shape)
df.head()


# In[5]:


df.info()
print("\nMissing values:\n",df.isnull().sum())
print("\nDuplicate rows:",df.duplicated().sum())


# In[6]:


print(df["label"].value_counts())
df["label"].value_counts().plot(kind="bar",title="Senteces per emotions")
plt.show()


# In[7]:


emotion_names={0:"sadness",1:"joy",2:"love",3:"anger",4:"fear",5:"surprise"}
df["label"]=df["label"].map(emotion_names)
test["label"]=test["label"].map(emotion_names)
print(df["label"].value_counts())


# In[8]:


from sklearn.feature_extraction.text import CountVectorizer
for emotion in df["label"].unique():
    cv=CountVectorizer(stop_words="english",max_features=8)
    cv.fit(df.loc[df["label"]==emotion,"text"])
    print(f"{emotion:9s}:{','.join(cv.get_feature_names_out())}")


# # Step 4-Clean the data

# In[9]:


import re
df=df.drop_duplicates(subset="text")


# In[10]:


def clean_text(text):
    text=str(text).lower()
    text=re.sub(r"http\S+"," ",text)
    text=re.sub(r"[^a-z\s]"," ",text)
    text=re.sub(r"\s+"," ",text).strip()
    return text


# In[11]:


df["clean_text"]=df["text"].apply(clean_text)
test["clean_text"]=test["text"].apply(clean_text)
df[["text","clean_text","label"]].head()


# # Step 5-Training and testing data

# In[12]:


X_train,y_train=df["clean_text"],df["label"]
X_test,y_test=test["clean_text"],test["label"]
print("Training sentences:",len(X_train),"Testing sentences:",len(X_test))


# # Step 6-Turn text into numbers(TF-IDF)

# In[13]:


from sklearn.feature_extraction.text import TfidfVectorizer
tfidf=TfidfVectorizer(stop_words="english",max_features=10000,ngram_range=(1, 2))
X_train_vect=tfidf.fit_transform(X_train)  #leans the words+ convert
X_test_vect=tfidf.transform(X_test) #only convert
print("Each sentence is now a row of",X_train_vect.shape[1],"numbers")


# # Step 7-train models

# In[14]:


from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score


# In[15]:


models={
    "Naive Bayes":MultinomialNB(),
    "Logistic Regrression":LogisticRegression(max_iter=1000),
    "Linear SVM":LinearSVC(),
}


# In[16]:


results=[]
for name,model in models.items():
    model.fit(X_train_vect,y_train)
    pred=model.predict(X_test_vect)
    results.append({"Model": name,
                   "Accuracy":accuracy_score(y_test,pred),
                   "Precision":precision_score(y_test,pred,average="macro",zero_division=0),
                   "Recall":recall_score(y_test,pred,average="macro"),
                   "F1":f1_score(y_test,pred,average="macro")})
results=pd.DataFrame(results).round(3).sort_values("F1",ascending=False)
results


# # Step 8-Evaluate and compare

# In[17]:


from sklearn.metrics import classification_report,ConfusionMatrixDisplay
best_name=results.iloc[0]["Model"]
best_model=models[best_name]
pred=best_model.predict(X_test_vect)
print("Best model:",best_name)
print(classification_report(y_test,pred))

fig,ax=plt.subplots(figsize=(7,6))
ConfusionMatrixDisplay.from_predictions(y_test,pred,ax=ax,cmap="Blues",xticks_rotation=45)
plt.title(f"Confusion matrix-{best_name}")
plt.show()


# In[18]:


train_pred=best_model.predict(X_train_vect)
print("Train F1:",round(f1_score(y_train,train_pred,average="macro"),3))
print("Test F1:",round(f1_score(y_test,pred,average="macro"),3))


# In[19]:


# Step 9-


# In[20]:


new=["I am so happy,I passed my exam!","I feel really lonely tonight",
    "Why does nobody listen to me,this is so irritating","I am scared about tommorow's interview"]
for sentence,p in zip(new,best_model.predict(tfidf.transform([clean_text(s) for s in new]))):
    print(f"{p:9s} <-{sentence}")


# In[21]:


import joblib
joblib.dump(best_model,"D:\\Resume-Screening-and-Job-Category-Classifier\\app_demo 1\\emotion_model.pkl")
joblib.dump(tfidf,"D:\\Resume-Screening-and-Job-Category-Classifier\\app_demo 1\\tfidf.pkl")
print("Saved emotion_model.pkl and tfidf.pkl")


# In[ ]:




