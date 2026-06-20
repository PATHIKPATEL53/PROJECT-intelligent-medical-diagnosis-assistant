# Intelligent Medical Diagnosis Assistant

# 1. Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# 2. Create Sample Dataset (You can replace with real dataset)
data = {
    'fever': [1,1,0,1,0,0,1,0,1,0],
    'cough': [1,0,1,1,0,1,0,0,1,0],
    'fatigue': [1,1,1,0,0,1,1,0,1,0],
    'headache': [1,0,1,1,0,1,1,0,1,0],
    'disease': ['Flu','Cold','Allergy','Flu','Healthy','Allergy','Flu','Healthy','Flu','Healthy']
}

df = pd.DataFrame(data)

print("Dataset:\n", df)

# 3. Data Preprocessing
# Features and Target
X = df.drop('disease', axis=1)
y = df['disease']

# Encode target labels
le = LabelEncoder()
y = le.fit_transform(y)

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Model Selection
model = RandomForestClassifier(n_estimators=100, random_state=42)

# 6. Train Model
model.fit(X_train, y_train)

# 7. Prediction
y_pred = model.predict(X_test)

# 8. Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 9. Prediction Function (User Input)
def predict_disease():
    print("\nEnter symptoms (1 = Yes, 0 = No)")
    
    fever = int(input("Fever: "))
    cough = int(input("Cough: "))
    fatigue = int(input("Fatigue: "))
    headache = int(input("Headache: "))
    
    user_data = np.array([[fever, cough, fatigue, headache]])
    
    prediction = model.predict(user_data)
    disease = le.inverse_transform(prediction)
    
    print("\nPredicted Disease:", disease[0])

# 10. Run Prediction
predict_disease()