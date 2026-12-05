#!/usr/bin/env python
# coding: utf-8

# ##Step 1-Understand the problem
# | Question | Answer |
# |---|---|
# |Target | **changes** -yearly medicals cost(US dollars) |
# |Task | **Regression** - the answer is a number |
# |Features | age,sex,bmi,children,smoker,region |
# |Measure | **MAE** (avrerage error in $) and **R2**|
# |User | an insurances company setting fair prices |

# # Step 2-Import  data-sets

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
sns.set_style("whitegrid")


# # Step 3-Explore Data

# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\insurance.csv")
print(df.shape)
df.head()


# In[4]:


sns.histplot(df["charges"],bins=40,kde=True)
plt.title("Yearly medical charges ($)")
plt.show()


# In[5]:


sns.boxplot(data=df,x="smoker",y="charges")
plt.title("Charges:smokers vs non-smokers")
plt.show()
print(df.groupby("smoker")["charges"].mean().round(0))


# In[6]:


sns.scatterplot(data=df,x="age",y="charges",hue="smoker",alpha=0.7)
plt.title("Age vs charges,coloured  by smoking")
plt.show()


# In[7]:


sns.heatmap(df.select_dtypes("number").corr(),annot=True,fmt=" .2f",cmap="plasma")
plt.title("Correlation betweeen number columns")
plt.show()


# # Step4-Data Cleaning

# In[8]:


df=df.drop_duplicates()
print(df.shape)
df.head()


# # Step 5-Turn text columns into numbers(one-hot encoding)

# In[9]:


df_encoded=pd.get_dummies(df,drop_first=True,dtype=int)
df_encoded.head()


# # Step 6-Split into training and testing data

# In[10]:


from sklearn.model_selection import train_test_split
X=df_encoded.drop(columns=["charges"]) #features
y=df_encoded["charges"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print("Training people:",len(X_train),"Testing people:",len(X_test))


# # Step 7-Train regression models

# In[11]:


from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score


# In[12]:


models={
    "Linear Regression":LinearRegression(),
    "Decision Tree":DecisionTreeRegressor(max_depth=5,random_state=42),
    "Random Forest":RandomForestRegressor(n_estimators=200,max_depth=6,random_state=42),
}


# In[13]:


results=[]
for name,model in models.items():
    model.fit(X_train,y_train)
    pred=model.predict(X_test)
    results.append({"Model":name,
                   "MAE ($)":mean_absolute_error(y_test,pred),
                   "RMSE ($)":np.sqrt(mean_squared_error(y_test,pred)),
                   "R2":r2_score(y_test,pred)})
results=pd.DataFrame(results).round(2).sort_values("R2",ascending=False)
results


# # Step 8-Evaluate and compare

# In[14]:


best_name=results.iloc[0]["Model"]
best_model=models[best_name]
pred=best_model.predict(X_test)
plt.figure(figsize=(6,6))
plt.scatter(y_test,pred,alpha=0.5)
lims=[0,max(y_test.max(),pred.max())]
plt.plot(lims,lims,"r--",label="perfect prediction")
plt.xlabel("Actual charges($)");plt.ylabel("Predicted charges($)")
plt.title(f"Actual vs Predicted-{best_name}")
plt.legend();plt.show()


# In[15]:


rf=models["Random Forest"]
pd.Series(rf.feature_importances_,index=X.columns).sort_values().plot(kind="barh",figsize=(7,4))
plt.title("Feature importance-Random Forest")
plt.show()


# In[16]:


for name,model in models.items():
    print(f"{name:18s} train R2={model.score(X_train,y_train):.3f} test R2={model.score(X_test,y_test)}")


# # Step 9-Predict a new person and save

# In[17]:


new_person=pd.DataFrame([{"age":35,"sex":"female","bmi":27.5,"children":1,"smoker":"no","region":"southeast"}])
new_encoded=pd.get_dummies(new_person,dtype=int).reindex(columns=X.columns,fill_value=0)
print(f"Predicted yearly charges:${best_model.predict(new_encoded)[0]:,.0f}")


# In[18]:


import joblib
joblib.dump(best_model,"D:\\Resume-Screening-and-Job-Category-Classifier\\app_demo2\\insurence_model.pkl")
joblib.dump(list(X.columns),"D:\\Resume-Screening-and-Job-Category-Classifier\\app_demo2\\model_columns.pkl")
print("Saved insurence_model.pkl and model_columns.pkl")


# In[ ]:




