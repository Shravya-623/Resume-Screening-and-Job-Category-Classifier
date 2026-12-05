# Resume-Screening-and-Job-Category-Classifier
Day 1-4 AI/ML project
Predict the job category of a candidate based on the content of their resume.

# Resume Screening and Job Category Classifier

## 1. Project Overview

This project uses Machine Learning and Natural Language Processing (NLP) to classify resumes into different job categories such as Data Science, HR, Java Developer, Python Developer, and other categories.

The system analyzes resume text and predicts the most suitable job category automatically.

## 2. Problem Statement

Recruiters receive many resumes for different job positions. Manually checking and sorting each resume is time-consuming. This project aims to automate resume classification using machine learning techniques.

## 3. Dataset

- **Dataset Name:** Updated Resume Dataset
- **Source:** Kaggle
- **Dataset Link:** https://www.kaggle.com/datasets/jillanisofttech/updated-resume-dataset
- **Original Records:** 962
- **Columns:** 2
- **Target Column:** Category
- **Input Column:** Resume
- **Number of Categories:** 25

After removing duplicate records, 166 records remained for model training and testing.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorizer
- Regex
- Jupyter Notebook

## 5. Methodology

1. **Data Loading:** Loaded the resume dataset using Pandas.
2. **Data Exploration:** Analyzed the dataset and job category distribution.
3. **Data Cleaning:** Removed duplicate records and cleaned resume text using Regex.
4. **Feature Extraction:** Converted resume text into numerical features using TF-IDF.
5. **Data Splitting:** Split the dataset into 80% training data and 20% testing data.
6. **Model Training:** Trained three machine learning classification models.
7. **Model Evaluation:** Compared the models using Accuracy, Precision, Recall, and Macro F1-score.
8. **Prediction:** Used the best model to predict job categories for new resume text.

## 6. Machine Learning Models

The following three classification models were trained:

- **K-Nearest Neighbors (KNN)**
- **Logistic Regression**
- **Naive Bayes**

## 7. Model Results

| Model | Accuracy | Precision | Recall | Macro F1-score |
|---|---:|---:|---:|---:|
| KNN | 73.5% | 61.7% | 70.0% | 0.641 |
| Logistic Regression | 58.8% | 40.5% | 50.0% | 0.428 |
| Naive Bayes | 41.2% | 19.6% | 28.0% | 0.219 |

### Best Model

KNN achieved the best performance with 73.5% accuracy and a Macro F1-score of 0.641. Therefore, KNN was selected as the best-performing model.

## 8. Prediction

The trained model was tested with new resume text examples to predict job categories such as:

- Data Science
- HR
- Java Developer
- Web Developer

## 9. Limitations

- The dataset contains only 166 records after duplicate removal.
- The number of resumes varies across job categories.
- The model may not always predict the correct category for every resume.
- Model performance can be improved using more training data.

## 10. Future Work

- Add more resume records to improve model performance.
- Develop a Streamlit application for uploading PDF resumes.
- Try advanced machine learning and deep learning models.
- Improve prediction performance through parameter tuning.

## 11. Conclusion

This project demonstrates how machine learning and NLP can be used to automate resume classification. Three classification models were trained and compared, and KNN achieved the best test performance with 73.5% accuracy.
