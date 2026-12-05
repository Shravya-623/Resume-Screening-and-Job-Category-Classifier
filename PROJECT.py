#!/usr/bin/env python
# coding: utf-8

# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")


# In[4]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\UpdatedResumeDataSet.csv")


# In[5]:


print(df)


# In[6]:


df.head()


# In[7]:


df.shape


# In[8]:


df.info()


# In[9]:


df.describe()


# In[10]:


df.isnull().sum()


# In[11]:


sns.histplot(df["Category"])


# In[12]:


sns.countplot(x=df["Category"])


# In[13]:


sns.boxplot(x=df["Category"],data=df)


# In[14]:


plt.figure(figsize=(8,5))
sns.boxplot(x=df["Category"],data=df)
plt.title("Screenig job")
plt.xlabel("analysis job")
plt.ylabel("Max match")
plt.show()


# In[15]:


get_ipython().system('pip install pandas numpy scikit-learn matplotlib seaborn')


# In[16]:


import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# In[17]:


df = pd.read_csv("C:\\Users\\Dell\\Downloads\\archive\\UpdatedResumeDataSet.csv")

print(df.head())
print(df.shape)
print(df.columns)


# In[18]:


print("Dataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nJob Categories:")
print(df["Category"].value_counts())


# In[19]:


plt.figure(figsize=(12, 6))

sns.countplot(
    data=df,
    y="Category",
    order=df["Category"].value_counts().index
)

plt.title("Number of Resumes in Each Job Category")
plt.xlabel("Number of Resumes")
plt.ylabel("Job Category")
plt.show()


# In[20]:


def clean_resume(text):

    text = str(text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', ' ', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Convert to lowercase
    text = text.lower()

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# In[21]:


df["Cleaned_Resume"] = df["Resume"].apply(clean_resume)

print(df[["Resume", "Cleaned_Resume"]].head())


# In[22]:


X = df["Cleaned_Resume"]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# In[23]:


tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("Training features:", X_train_tfidf.shape)
print("Testing features:", X_test_tfidf.shape)


# In[24]:


knn_model = KNeighborsClassifier(
    n_neighbors=5,
    metric="cosine",
    weights="distance"
)

# Train model
knn_model.fit(X_train_tfidf, y_train)

# Prediction
knn_pred = knn_model.predict(X_test_tfidf)

# Accuracy
knn_accuracy = accuracy_score(y_test, knn_pred)

print("KNN Accuracy:", knn_accuracy * 100)


# In[25]:


lr_model = LogisticRegression(
    max_iter=1000
)

# Train model
lr_model.fit(X_train_tfidf, y_train)

# Prediction
lr_pred = lr_model.predict(X_test_tfidf)

# Accuracy
lr_accuracy = accuracy_score(y_test, lr_pred)

print("Logistic Regression Accuracy:", lr_accuracy * 100)


# In[26]:


results = pd.DataFrame({
    "Model": ["KNN", "Logistic Regression"],
    "Accuracy": [
        knn_accuracy * 100,
        lr_accuracy * 100
    ]
})

print(results)


# In[27]:


plt.figure(figsize=(8, 5))

sns.barplot(
    data=results,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.show()


# In[28]:


print("Logistic Regression Classification Report")

print(classification_report(y_test, lr_pred))


# In[29]:


cm = confusion_matrix(y_test, lr_pred)

plt.figure(figsize=(12, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=lr_model.classes_,
    yticklabels=lr_model.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.show()


# In[30]:


import joblib

if lr_accuracy >= knn_accuracy:
    best_model = lr_model
    model_name = "Logistic Regression"
else:
    best_model = knn_model
    model_name = "KNN"

joblib.dump(best_model, "resume_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Best Model:", model_name)
print("Model saved successfully!")


# In[31]:


new_resume = """
Python developer with experience in machine learning,
data analysis, SQL, Python, pandas and scikit-learn.
Experience in building machine learning projects.
"""

cleaned = clean_resume(new_resume)

# Convert resume into numerical features
resume_vector = tfidf.transform([cleaned])

# Predict job category
prediction = best_model.predict(resume_vector)

print("Predicted Job Category:", prediction[0])


# In[32]:


df["Resume_Length"] = df["Resume"].astype(str).apply(len)
df["Word_Count"] = df["Resume"].astype(str).apply(lambda x: len(x.split()))


# In[33]:


plt.figure(figsize=(8,5))
sns.countplot(data=df, x="Category")
plt.title("Resume Category Count")
plt.xticks(rotation=90)
plt.show()


# In[34]:


plt.figure(figsize=(8,5))
sns.heatmap(df[["Resume_Length","Word_Count"]].corr(),
            annot=True, cmap="coolwarm")
plt.title("Resume Feature Correlation")
plt.show()


# In[35]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="Category", y="Resume_Length")
plt.title("Resume Length vs Category")
plt.xticks(rotation=90)
plt.show()


# In[36]:


plt.figure(figsize=(8,5))
sns.barplot(data=results, x="Model", y="Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0,100)
plt.show()


# In[37]:


plt.figure(figsize=(8,5))
sns.histplot(data=df, x="Resume_Length", bins=20, kde=True)
plt.title("Resume Length Distribution")
plt.xlabel("Resume Length")
plt.show()


# In[ ]:




