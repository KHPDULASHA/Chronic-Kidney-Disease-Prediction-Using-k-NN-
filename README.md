# 🩺 Chronic Kidney Disease Classification using k-Nearest Neighbour (k-NN)

## 📌 Project Overview

This project implements a **k-Nearest Neighbour (k-NN)** classification model to predict **Chronic Kidney Disease (CKD)** using clinical data collected from hospital patients over a two-month period.
The study includes data preprocessing, dimensionality reduction using **PCA**, and performance evaluation for different values of **k**.

The model achieved its **highest accuracy of 97.5% at k = 1**.

---

## 📂 Dataset

* **Source:** Chronic Kidney Disease dataset (ARFF format)
* **Attributes:** 24 medical features

  * Numerical (age, blood pressure, serum creatinine, hemoglobin, etc.)
  * Categorical (hypertension, diabetes, anemia, appetite, etc.)
* **Target variable:** `class` (CKD / Not CKD)
* **Challenges:** Missing values, mixed data types

---

## ⚙️ Methodology

### Steps followed:

1. Load dataset from ARFF file
2. Replace missing values (`?`) with NaN
3. Impute missing values:

   * Numerical → Mean
   * Categorical → Most frequent
4. Encode categorical variables using Label Encoding
5. Scale features using StandardScaler
6. Apply PCA (retain 95% variance)
7. Split dataset:

   * 80% Training
   * 20% Testing
   * `random_state = 42`
8. Train k-NN models for k = 1 to 20
9. Evaluate accuracy and select best k
10. Generate classification report for best model

---

## 🧠 Dimensionality Reduction

* **Technique:** Principal Component Analysis (PCA)
* **Variance retained:** 95%
* **Benefits:**

  * Noise reduction
  * Improved stability
  * Faster computation
  * Reduced overfitting

---

## 📊 Results

### 🔹 Best Model

* **Optimal k:** `k = 1`
* **Test Accuracy:** **97.5%**

### 🔹 Classification Report

| Class                | Precision | Recall | F1-Score | Support |
| -------------------- | --------- | ------ | -------- | ------- |
| 0 (Non-CKD)          | 0.98      | 0.98   | 0.98     | 52      |
| 1 (CKD)              | 0.96      | 0.96   | 0.96     | 28      |
| **Overall Accuracy** |           |        | **0.97** | 80      |

---

## 📈 Effect of k Parameter

* **Low k (1–3):** High accuracy but sensitive to noise
* **Optimal region:** k = 1 produced the best result in this dataset
* **High k (>10):** Gradual decline due to underfitting
* **Observation:** PCA helped stabilize performance even at low k values

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* scikit-learn
* matplotlib
* liac-arff

---

## ▶️ How to Run

```bash
pip install numpy pandas matplotlib scikit-learn liac-arff
python main.py
```

Make sure the dataset path is correctly set:

```python
file_path = 'Chronic_Kidney_Disease/chronic_kidney_disease_full.arff'
```

---

## 📌 Conclusion

The k-NN classifier, combined with proper preprocessing and PCA, achieved high accuracy in predicting Chronic Kidney Disease.
The experiment highlights the importance of:

* Data cleaning
* Feature scaling
* Dimensionality reduction
* Careful selection of k

---

## 📚 References

* UCI Machine Learning Repository – CKD Dataset
* Scikit-learn Documentation
* NumPy & Pandas Documentation


