# 📊 Customer Churn Prediction (Machine Learning Project)

## 🚀 Project Overview

This project predicts whether a customer will churn (leave the service) using Machine Learning models.

Churn prediction helps businesses:

* Improve customer retention
* Identify at-risk customers
* Increase revenue

---

## 📂 Dataset

We used the **Telco Customer Churn Dataset**.

Features include:

* Customer demographics
* Account information
* Services used
* Target variable: `Churn`

---

## ⚙️ Tech Stack

* Python 🐍
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn
* Streamlit (for deployment)

---

## 🧠 ML Models Used

* Logistic Regression
* Random Forest Classifier

---

## 🔧 Hyperparameter Tuning

We used:

* GridSearchCV
* RandomizedSearchCV

Best model selected based on **ROC-AUC score**

---

## 📊 Model Performance

* Accuracy: ~XX%
* ROC-AUC Score: ~XX

---

## 📁 Project Structure

```
churn-project/
│
├── data/
│   └── churn.csv
│
├── notebooks/
│   └── analysis.ipynb
│
├── model/
│   └── churn_model.pkl
│
├── app.py
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run Locally

1. Clone the repository:

```
git clone https://github.com/your-username/churn-project.git
```

2. Install dependencies:

```
pip install -r requirements.txt
```

3. Run the app:

```
streamlit run app.py
```

---

## 🌐 Deployment

This project is deployed using Streamlit Cloud.

---

## 💡 Key Insights

* Customers with month-to-month contracts churn more
* Higher monthly charges increase churn probability
* Long-term customers are less likely to churn

---

## 👨‍💻 Author

Prateek savaliya 

