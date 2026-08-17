# Sonar Signal Classification using K-Nearest Neighbors (KNN)

A machine learning classification project that uses the **K-Nearest Neighbors (KNN)** algorithm to classify sonar signals as either **Mine (M)** or **Rock (R)**.

The project follows a complete machine learning workflow, including exploratory data analysis, data preprocessing, feature scaling, Pipeline-based model construction, hyperparameter tuning using GridSearchCV, cross-validation, model evaluation, and saving the final trained model using Joblib.

---

## 📌 Project Overview

Sonar signal classification is a binary classification problem where numerical measurements obtained from sonar signals are used to distinguish between different types of detected objects.

In this project, **K-Nearest Neighbors (KNN)** is used to classify sonar signals into two classes:

- **M — Mine**
- **R — Rock**

The project focuses not only on training a KNN model, but also on understanding the data, applying appropriate preprocessing, scaling the features, selecting the optimal value of `K`, and evaluating the final model on unseen test data.

---

## 🎯 Problem Statement

The objective of this project is to build a machine learning classification model capable of distinguishing between sonar signals corresponding to **mines and rocks**.

The target variable is a binary categorical label:

| Label | Meaning |
|------|---------|
| M | Mine |
| R | Rock |

Therefore, this project is a **binary classification problem**.

---

## 📊 Dataset

The dataset contains numerical sonar signal measurements represented by **60 frequency-based features**.

The feature columns are named:

```text
Freq_1, Freq_2, Freq_3, ..., Freq_60
```

The target column is:

```text
Label
```

Each observation contains 60 numerical input features and one target label representing either a Mine (`M`) or Rock (`R`).

> **Note:** The original dataset is not included in this repository. The notebook currently loads the dataset from the local environment used during development. To reproduce the project, the dataset should be available locally and the dataset path in the notebook should be updated accordingly.

---

## 🧠 Machine Learning Workflow

The project follows a structured machine learning workflow:

1. Data loading
2. Data inspection and understanding
3. Exploratory Data Analysis (EDA)
4. Feature-target separation
5. Train-test split
6. Feature scaling using StandardScaler
7. Pipeline construction
8. KNN model creation
9. Hyperparameter tuning using GridSearchCV
10. 5-fold cross-validation
11. Evaluation on the test dataset
12. Confusion matrix analysis
13. Saving the final trained model using Joblib

---

## 📊 Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the structure and characteristics of the sonar dataset before model training.

The analysis included:

- Inspecting the dataset
- Understanding feature distributions
- Examining relationships between features
- Analyzing the target variable
- Studying correlations between numerical features
- Visualizing patterns within the data

EDA helped establish a better understanding of the dataset before applying machine learning techniques.

---

## ⚙️ Data Preprocessing

The dataset was prepared before training the KNN classifier.

The preprocessing workflow included:

- Separating the input features from the target variable
- Splitting the dataset into training and testing sets
- Standardizing the numerical features
- Building a preprocessing and model Pipeline

The dataset was divided using:

```text
Training data: 90%
Testing data: 10%
Random state: 42
```

Feature scaling is particularly important for KNN because the algorithm relies on distance calculations between observations. Standardization ensures that features with different numerical scales do not disproportionately influence those distance calculations.

---

## 🔄 Pipeline

A Scikit-learn `Pipeline` was used to combine feature scaling and the KNN classifier into a single workflow.

The Pipeline consists of:

```text
StandardScaler
      ↓
KNeighborsClassifier
```

This approach keeps preprocessing and model training connected and ensures that the same transformation workflow is used during model fitting and prediction.

---

## 🤖 Model Used

### K-Nearest Neighbors (KNN)

The primary classification algorithm used in this project is **K-Nearest Neighbors (KNN)**.

KNN classifies an observation based on the classes of its nearest neighboring observations in the feature space.

The most important hyperparameter explored in this project was:

```text
n_neighbors (K)
```

Different values of `K` can significantly affect the model's classification performance, so hyperparameter tuning was performed to identify a suitable value.

---

## 🔧 Hyperparameter Tuning

`GridSearchCV` was used to determine the best value of `K`.

The search evaluated:

```text
K = 1 to 29
```

using:

```text
5-fold cross-validation
```

and:

```text
Scoring metric: Accuracy
```

The GridSearchCV configuration was applied directly to the complete Pipeline containing `StandardScaler` and `KNeighborsClassifier`.

This allowed the scaling and KNN classification steps to be evaluated together during cross-validation.

---

## 🏆 Best Model Configuration

The hyperparameter search selected:

```text
Best K (n_neighbors): 1
```

The corresponding mean cross-validation accuracy was approximately:

```text
84.54%
```

The final saved model is the fitted GridSearchCV model containing the preprocessing Pipeline and optimized KNN classifier.

---

## 📈 Model Evaluation

The final model was evaluated on the held-out test dataset.

The evaluation included:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These metrics provide a more complete view of the classifier's performance than accuracy alone.

---

## 📌 Results

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|------|----------:|-------:|---------:|--------:|
| **M — Mine** | 0.92 | 0.92 | 0.92 | 13 |
| **R — Rock** | 0.88 | 0.88 | 0.88 | 8 |
| **Accuracy** | — | — | **0.90** | **21** |
| **Macro Average** | 0.90 | 0.90 | 0.90 | 21 |
| **Weighted Average** | 0.90 | 0.90 | 0.90 | 21 |

### Performance Summary

- **Test Accuracy:** 90%
- **Precision — Mine:** 92%
- **Recall — Mine:** 92%
- **F1-Score — Mine:** 92%
- **Precision — Rock:** 88%
- **Recall — Rock:** 88%
- **F1-Score — Rock:** 88%

The final model achieved an overall **90% accuracy** on the held-out test set.

For the Mine class, the model achieved a **92% recall**, correctly identifying 92% of the actual Mine samples in the test set.

For the Rock class, the model achieved an **88% recall**, correctly identifying 88% of the actual Rock samples in the test set.

---

## 🔲 Confusion Matrix

The confusion matrix obtained from the test predictions was:

```text
[[12,  1],
 [ 1,  7]]
```

This indicates:

- 12 Mine samples were correctly classified.
- 1 Mine sample was classified as Rock.
- 1 Rock sample was classified as Mine.
- 7 Rock samples were correctly classified.

The confusion matrix provides a direct view of the model's correct and incorrect classifications.

---

## 💾 Saved Model

The final trained model was serialized using **Joblib**.

The saved model file is:

```text
Sonar_Mine_Prediction_Model.joblib
```

The saved artifact contains the trained GridSearchCV model, including the preprocessing Pipeline and KNN classifier.

This allows the trained model to be loaded later without repeating the complete training process.

Example:

```python
from joblib import load

loaded_model = load("Sonar_Mine_Prediction_Model.joblib")
```

---

## 📁 Project Structure

```text
sonar-knn-classifier/
│
├── KNN Project.ipynb
├── Sonar_Mine_Prediction_Model.joblib
├── requirements.txt
├── README.md
└── .gitignore
```

If evaluation plots are added later, the structure can be extended with an `images/` directory.

---

## 🛠️ Technologies & Libraries

The project was developed using:

- **Python**
- **NumPy**
- **Pandas**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **Joblib**
- **Jupyter Notebook**

### Main Scikit-learn Components

- `train_test_split`
- `StandardScaler`
- `KNeighborsClassifier`
- `Pipeline`
- `GridSearchCV`
- `classification_report`
- `confusion_matrix`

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
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Open the notebook

Open:

```text
KNN Project.ipynb
```

### 6. Provide the dataset

Make sure the sonar dataset is available locally.

The notebook currently contains a local dataset path, so update that path according to your local environment before running the notebook from the beginning.

---

## 🔍 Key Learnings

Through this project, I worked with several important machine learning concepts:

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
- Cross-validation
- Model evaluation
- Classification reports
- Confusion matrices
- Model serialization using Joblib

---

## 💡 Why Feature Scaling Matters for KNN

KNN is a distance-based algorithm.

Because the algorithm determines neighboring observations using distances in feature space, differences in feature scales can affect which observations are considered neighbors.

For this reason, the project applies `StandardScaler` before the KNN classifier through a Scikit-learn Pipeline.

This makes the preprocessing workflow consistent during both training and prediction.

---

## 🔮 Future Improvements

Possible improvements to this project include:

- Comparing KNN with Logistic Regression, SVM, Random Forest, and other classifiers
- Evaluating additional KNN hyperparameters such as distance metrics and weighting strategies
- Performing more extensive cross-validation
- Adding ROC-AUC and Precision-Recall analysis
- Adding model comparison visualizations
- Creating a reusable prediction script
- Building an interactive prediction interface
- Deploying the trained model as an API or web application

---

## ⚠️ Limitations

The reported performance is based on a single train-test split used in this project.

Therefore, the reported **90% test accuracy** should not be interpreted as a universal performance measure for sonar classification.

The dataset is also not included in this repository, so the notebook requires the dataset to be available separately for complete reproduction.

---

## 📚 Disclaimer

This project was developed for **educational and machine learning practice purposes**.

The model demonstrates the application of KNN classification to sonar signal data and should not be interpreted as a production-ready detection system.

---

## 👨‍💻 Author

**Siddharth Patil**

B.Tech — Artificial Intelligence & Data Science

GitHub:  
https://github.com/SiddharthPatil-57

---

⭐ If you found this project useful, feel free to explore the repository and the accompanying notebook.
