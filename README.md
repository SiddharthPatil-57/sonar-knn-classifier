# Sonar Signal Classification using K-Nearest Neighbors (KNN)

A machine learning classification project that uses the **K-Nearest Neighbors (KNN)** algorithm to classify sonar signals as either **Mine (M)** or **Rock (R)**.

The project follows a complete machine learning workflow, including exploratory data analysis, data preprocessing, feature scaling, Pipeline-based model construction, hyperparameter tuning using GridSearchCV, cross-validation, model evaluation, and saving the final trained model using Joblib.

---

## 📌 Project Overview

Sonar signal classification is a **binary classification problem** where numerical measurements obtained from sonar signals are used to distinguish between mines and rocks.

In this project, **K-Nearest Neighbors (KNN)** is used to classify sonar signals into two classes:

- **M — Mine**
- **R — Rock**

The project focuses not only on training a KNN classifier, but also on understanding the dataset, applying appropriate preprocessing, scaling the features, selecting a suitable value of `K`, and evaluating the final model on unseen test data.

---

## 🎯 Problem Statement

The objective of this project is to build a machine learning classification model capable of distinguishing sonar signals corresponding to **mines and rocks**.

The target variable is a binary categorical label:

| Label | Meaning |
|-------|---------|
| M | Mine |
| R | Rock |

Therefore, this project is a **binary classification problem**.

---

## 📊 Dataset

The dataset contains numerical sonar signal measurements represented by **60 frequency-based features**.

The feature columns are:

```text
Freq_1, Freq_2, Freq_3, ..., Freq_60
```

The target column is:

```text
Label
```

Each observation contains **60 numerical input features** and one target label representing either a Mine (`M`) or Rock (`R`).

> **Note:** The original dataset is not included in this repository. The notebook currently loads the dataset from the local development environment used during development. To reproduce the project, the dataset should be available locally and the dataset path in the notebook should be updated accordingly.

---

## 🧠 Machine Learning Workflow

The project follows a structured machine learning workflow:

1. Data loading
2. Data inspection and understanding
3. Exploratory Data Analysis (EDA)
4. Feature-target separation
5. Train-test split
6. Feature scaling using `StandardScaler`
7. Pipeline construction
8. KNN model creation
9. Hyperparameter tuning using `GridSearchCV`
10. 5-fold cross-validation
11. Model evaluation
12. Confusion matrix analysis
13. Saving the final trained model using Joblib

---

## 📊 Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset and examine the characteristics of the sonar signal measurements.

The analysis included:

- Dataset structure and information
- Feature analysis
- Target variable analysis
- Distribution analysis
- Correlation analysis
- Visualization of relevant patterns

EDA helped provide a better understanding of the dataset before applying preprocessing and training the machine learning model.

---

## ⚙️ Data Preprocessing

The dataset was prepared for machine learning before model training.

The preprocessing workflow included:

- Separating input features (`X`) and target variable (`y`)
- Splitting the dataset into training and testing sets
- Standardizing the numerical features using `StandardScaler`

Feature scaling is particularly important for KNN because the algorithm relies on distance calculations. Standardization prevents features with larger numerical ranges from disproportionately influencing the distance between observations.

---

## 🔄 Train-Test Split

The dataset was divided into training and testing subsets using `train_test_split`.

The test set was kept separate from model training and hyperparameter tuning so that the final model could be evaluated on unseen data.

The held-out test set contained **21 samples**.

---

## 🤖 Model Used

### K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised machine learning algorithm that classifies a new observation based on the classes of its nearest neighboring observations.

For a new observation, KNN:

1. Calculates the distance between the new observation and training observations.
2. Identifies the nearest `K` observations.
3. Examines their class labels.
4. Assigns the class based on the majority vote of the nearest neighbors.

In this project, KNN is used to classify sonar signals as either **Mine** or **Rock**.

---

## 🔗 Pipeline-Based Model Construction

A Scikit-learn `Pipeline` was used to combine feature scaling and KNN classification into a single machine learning workflow.

The pipeline consists of:

```text
StandardScaler
      ↓
KNeighborsClassifier
```

This approach ensures that preprocessing and model training are handled consistently during cross-validation, testing, and future predictions.

It also helps prevent data leakage by ensuring that scaling is performed appropriately within the cross-validation process.

---

## 🔧 Hyperparameter Tuning

`GridSearchCV` was used to identify the best value of `K` for the KNN classifier.

The hyperparameter explicitly explored was:

- `n_neighbors`

The notebook evaluated values of `K` from **1 to 29**.

The GridSearchCV configuration used:

```text
Cross-validation: 5-fold
Scoring metric: Accuracy
Hyperparameter: n_neighbors
Search range: 1 to 29
```

### Best KNN Configuration

The GridSearchCV results identified the following best configuration:

```text
Best Parameters:

n_neighbors = 1
```

The final model therefore used **K = 1** as the selected number of neighbors.

The `weights` and `metric` parameters were not included in the GridSearchCV parameter grid and therefore were not independently tuned in this project.

---

## 📈 Cross-Validation Performance

The KNN model was evaluated using **5-fold cross-validation** during hyperparameter tuning.

For each candidate value of `K`, GridSearchCV calculated the mean test accuracy.

The best-performing configuration achieved a mean cross-validation accuracy of approximately **84.57%** with:

```text
K = 1
```

The notebook also includes a visualization of:

**K Value vs Mean Test Score**

This plot shows how the model's cross-validation performance changes as the number of neighbors increases.

The final value of `K` was selected based on the GridSearchCV results.

---

## 📉 Model Evaluation

The final KNN classifier was evaluated on the held-out test dataset.

The evaluation included:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These metrics provide a more complete understanding of the classifier's performance than accuracy alone.

---

## 📌 Results

The final KNN classifier achieved **90% accuracy** on the held-out test set.

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|----------:|-------:|---------:|--------:|
| **M — Mine** | 0.92 | 0.92 | 0.92 | 13 |
| **R — Rock** | 0.88 | 0.88 | 0.88 | 8 |
| **Accuracy** | — | — | **0.90** | **21** |
| **Macro Average** | **0.90** | **0.90** | **0.90** | **21** |
| **Weighted Average** | **0.90** | **0.90** | **0.90** | **21** |

### Performance Summary

- **Test Accuracy:** 90%
- **Precision — Mine:** 92%
- **Recall — Mine:** 92%
- **F1-Score — Mine:** 92%
- **Precision — Rock:** 88%
- **Recall — Rock:** 88%
- **F1-Score — Rock:** 88%

The final KNN classifier achieved **90% accuracy** on the held-out test set.

For the **Mine** class, the model achieved **92% recall**, correctly identifying **12 out of 13** actual Mine samples.

For the **Rock** class, the model achieved **88% recall**, correctly identifying **7 out of 8** actual Rock samples.

The results indicate balanced classification performance across both classes, with only **two misclassifications** in the 21-sample test set.

---

## 🟪 Confusion Matrix

The confusion matrix obtained from the test predictions was:

```text
[[12, 1],
 [ 1, 7]]
```

This indicates:

- **12 Mine samples** were correctly classified.
- **1 Mine sample** was classified as Rock.
- **1 Rock sample** was classified as Mine.
- **7 Rock samples** were correctly classified.

The confusion matrix provides a direct view of the model's correct and incorrect classifications across both classes.

---

## 💾 Saved Model

The final trained model was serialized using **Joblib**.

The saved model file is:

```text
Sonar_Mine_Prediction_Model.joblib
```

The saved artifact contains the trained GridSearchCV model and its Pipeline, allowing the trained machine learning workflow to be loaded later without retraining from scratch.

The Pipeline consists of:

```text
StandardScaler
      ↓
KNeighborsClassifier
```

This allows feature scaling and KNN classification to remain part of the same saved workflow.

---

## 📁 Project Structure

```text
sonar-knn-classifier/
│
├── Sonar_KNN_Classifier.ipynb
├── Sonar_Mine_Prediction_Model.joblib
├── README.md
└── .gitignore
```

---

## 🛠️ Technologies Used

- **Python**
- **NumPy**
- **Pandas**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **Joblib**
- **Jupyter Notebook**

---

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/SiddharthPatil-57/sonar-knn-classifier.git
```

### 2. Navigate to the project directory

```bash
cd sonar-knn-classifier
```

### 3. Install the required dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Open the notebook

Open:

```text
Sonar_KNN_Classifier.ipynb
```

Make sure the dataset is available locally and update the dataset path in the notebook if required.

Run the notebook cells to reproduce the data analysis, preprocessing, hyperparameter tuning, model evaluation, and model serialization workflow.

---

## 🔍 Key Learnings

Through this project, I worked with several important machine learning concepts, including:

- Exploratory Data Analysis
- Binary classification
- Feature-target separation
- Train-test splitting
- Feature scaling
- StandardScaler
- K-Nearest Neighbors
- Distance-based classification
- Scikit-learn Pipelines
- Hyperparameter tuning
- GridSearchCV
- 5-fold cross-validation
- Model selection
- Classification metrics
- Confusion Matrix
- Model serialization using Joblib

---

## 💡 Why KNN?

KNN was selected for this project because it is an intuitive distance-based classification algorithm that can classify observations based on the similarity of their feature values to nearby training observations.

Since KNN is sensitive to feature scale and the choice of `K`, feature standardization and hyperparameter tuning were important parts of the modeling process.

---

## 🔮 Future Improvements

Possible improvements to this project include:

- Comparing KNN with Logistic Regression, SVM, Random Forest, and other classification algorithms
- Performing broader hyperparameter tuning
- Evaluating different distance metrics
- Performing feature selection or dimensionality reduction
- Testing the model on additional unseen data
- Building an interactive prediction interface
- Deploying the trained model as an API or web application

---

## ⚠️ Disclaimer

This project is developed for **educational and machine learning practice purposes**.

The model is intended to demonstrate a machine learning classification workflow and should not be interpreted as a production-grade sonar detection system without further validation, testing, and domain-specific evaluation.

---

## 👨‍💻 Author

**Siddharth Patil**

B.Tech — Artificial Intelligence & Data Science

GitHub: [SiddharthPatil-57](https://github.com/SiddharthPatil-57)

---

## ⭐ Project Summary

This project demonstrates an end-to-end implementation of **K-Nearest Neighbors for binary sonar signal classification**, with emphasis on proper preprocessing, Pipeline-based model construction, hyperparameter tuning, cross-validation, and evaluation on unseen test data.

The final model achieved **90% test accuracy**, with balanced classification performance across the Mine and Rock classes.
