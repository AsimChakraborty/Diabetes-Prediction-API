# 🩺 Diabetes Prediction API & Frontend

This project predicts **Diabetes** using the [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).  
It includes:

✅ Machine learning model training (multiple classifiers)  
✅ FastAPI backend (async, with `/predict`, `/health`, `/metrics`)  
✅ Dockerized API (Render-ready)  
✅ Streamlit frontend for user-friendly prediction  

---

---

## 📊 Dataset

- **Source:** [Pima Indians Diabetes Dataset (Kaggle)](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)  
- Place the CSV as `data/diabetes.csv`  

**Features used:**
- Pregnancies  
- Glucose  
- BloodPressure  
- SkinThickness  
- Insulin  
- BMI  
- DiabetesPedigreeFunction  
- Age  

**Target:** `Outcome` (0 = Not Diabetic, 1 = Diabetic)

---

## ⚙️ Model Training

The training script tries **5 classifiers**:
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Decision Tree  

Evaluation Metrics: **Accuracy, Precision, Recall, F1 Score**  
The **best model (by F1 Score)** is saved as `models/diabetes_model.pkl`  
Metrics are saved in `metrics/metrics.json`

**Run training:**
```bash
# create venv and install deps
python -m venv .venv && source .venv/bin/activate   # (Linux/Mac)
# on Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt

# train model
python training/train.py


