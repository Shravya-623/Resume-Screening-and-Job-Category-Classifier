# Resume-Screening-and-Job-Category-Classifier
# Resume Screening and Job Category Classifier

A machine learning project that reads a resume and predicts its job category, such as Data Science, HR, Java Developer, Python Developer, Web Designing, etc.

**Live App:** Coming soon | **Dataset:** [Updated Resume Dataset (Kaggle)](https://www.kaggle.com/datasets/jillanisofttech/updated-resume-dataset)

## Problem

Recruiters receive many resumes for different job positions. Manually screening and identifying suitable job categories takes time.

This project uses Machine Learning and Natural Language Processing (NLP) to classify resumes into their respective job categories.

## Data

- 962 resumes in the original dataset, with 2 columns: Category and Resume.
- 25 different job categories.
- No missing values in the original dataset.
- Found and removed 796 duplicate resumes.
- Final dataset after duplicate removal: 166 resumes.

## What I did

1. Explored the dataset: dataset information, missing values, duplicate records and category counts.
2. Performed EDA using bar charts, histograms and boxplots.
3. Created numerical features: Word Count and Character Count.
4. Identified important words in each job category using CountVectorizer.
5. Cleaned resume text: lowercase conversion, removed URLs, email addresses, numbers and special characters.
6. Split the dataset into 80% training data and 20% testing data.
7. Converted resume text into numerical features using TF-IDF.
8. Trained 3 classification models: K-Nearest Neighbors (KNN), Logistic Regression and Naive Bayes.
9. Evaluated models using Accuracy, Precision, Recall and Macro F1-score.
10. Compared model performance and selected the best model.
11. Tested the trained model using new resume text.
12. Saved the trained model and TF-IDF vectorizer using Joblib.

## Charts

- Number of Resumes per Job Category
- Distribution of Resume Word Count
- Resume Word Count by Job Category (Boxplot)
- Distribution of Resume Character Count
- Model Accuracy Comparison
- Confusion Matrix

## Results

| Model | Accuracy | Precision | Recall | Macro F1 |
|---|---:|---:|---:|---:|
| KNN | 0.735 | 0.617 | 0.700 | 0.641 |
| Logistic Regression | 0.588 | 0.405 | 0.500 | 0.428 |
| Naive Bayes | 0.412 | 0.196 | 0.280 | 0.219 |

**Best Model:** K-Nearest Neighbors (KNN), because it achieved the highest Macro F1-score of 0.641 and accuracy of 73.5%.

## My Findings

- The dataset contains 25 different job categories.
- Java Developer has the highest number of resumes in the original dataset.
- Resume lengths vary across different job categories.
- TF-IDF converts resume text into numerical features for machine learning.
- KNN performed better than Logistic Regression and Naive Bayes.
- KNN achieved a training Macro F1-score of 1.00 and testing Macro F1-score of 0.641, indicating a gap between training and testing performance.

## Prediction

Tested the trained KNN model using new resume text.

Example predictions:
- Python and machine learning skills → Data Science
- Recruitment and payroll skills → HR
- Java and Spring Boot skills → Java Developer

## Saved Model

- `resume_model.pkl` – Saved KNN classification model.
- `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer.

## How to Run

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Open Jupyter Notebook:

```bash
jupyter notebook
```

Open `RESUME.ipynb` and execute all cells.

## Files

- `RESUME.ipynb` – Complete project code: data loading, cleaning, EDA, feature extraction, model training, evaluation and prediction.
- `resume_model.pkl` – Saved trained KNN model.
- `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer.
- Dataset – Updated Resume Dataset from Kaggle.

## Tools and Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, NLP, TF-IDF, CountVectorizer, KNN, Logistic Regression, Naive Bayes, Joblib, Jupyter Notebook, GitHub.

---

*Built by [Your Name], BCA, Dr. B. B. Hegde First Grade College, Kundapura, during the AI/ML Project Training at MSDC, School of IT Skills, 2026.*
