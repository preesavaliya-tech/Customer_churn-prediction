import pandas as pd
import seaborn as sns 
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split,RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv(r'D:\welcome\Churn.csv')
# print(df.head())

# Handle Missing Values

# print(df.isnull().sum())
# print(df.dropna(inplace=True))

# Encode Categorical data 

le = LabelEncoder()

for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])
    print(df[col])

# Feature Scaling 

scaler = StandardScaler()

X= df.drop('Churn',axis=1)
Y = df['Churn']

X_scaled = scaler.fit_transform(X)

# Train-Test Split 

X_train,X_test ,Y_train,Y_test = train_test_split(X_scaled,Y,test_size=0.2,random_state=42)

# Train Models 

# Logistic Regression


lr = LogisticRegression()
lr.fit(X_train,Y_train)

y_pred_lr = lr.predict(X_test)


# Random Forest 

rf = RandomForestClassifier()
rf.fit(X_train,Y_train)

y_pred_rf = rf.predict(X_test)


# Evaluate Model 

print("Logistic Regression Accuracy:", accuracy_score(Y_test, y_pred_lr))
print("Random Forest Accuracy:", accuracy_score(Y_test, y_pred_rf))
print(classification_report(Y_test, y_pred_rf))


# confusion Matrix 

sns.heatmap(confusion_matrix(Y_test,y_pred_rf),annot=True)
plt.show()

# Feature Importance (Important for Business Insights)


importance = rf.feature_importances_
features = X.columns

sns.barplot(x=importance, y=features)
plt.title("Feature Importance")
plt.show()


# Hyperparamter tuning 

rF= RandomForestClassifier(random_state=42)

# Define Hyperparameter Grid 

param_dist = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [None, 10, 20, 30, 50],
    'min_samples_split': [2, 5, 10, 15],
    'min_samples_leaf': [1, 2, 4, 6],
    'bootstrap': [True, False]
}


random_search = RandomizedSearchCV(
    estimator=rF,
    param_distributions=param_dist,
    n_iter=20,              # number of random combinations
    cv=5,                   # cross-validation
    scoring='roc_auc',      # better for churn
    n_jobs=-1,
    verbose=2,
    random_state=42
)

# Train The Model 

random_search.fit(X_train, Y_train)

print("Best Parameters:", random_search.best_params_)

best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test)

print("Accuracy:", accuracy_score(Y_test, y_pred))
print(classification_report(Y_test, y_pred))


# ROC-AUC Score (Important for Churn) 

y_prob = best_model.predict_proba(X_test)[:,1]
print("ROC-AUC Score:", roc_auc_score(Y_test, y_prob))




