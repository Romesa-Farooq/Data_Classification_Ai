# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 2. Load dataset
print("Loading dataset...")
data = pd.read_csv("Iris.csv")

print("\nFirst 5 rows:")
print(data.head())

# 3. Data Preprocessing
print("\nPreprocessing data...")

# Drop unnecessary column
data = data.drop("Id", axis=1)

# Features and target
X = data.drop("Species", axis=1)
y = data["Species"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling (VERY IMPORTANT for KNN)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Preprocessing complete!")

# 4. Train KNN Model
print("\nTraining KNN model...")

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

print("Model training complete!")

# 5. Model Evaluation
print("\nEvaluating model...")

y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Visualization - Confusion Matrix
print("\nDisplaying Confusion Matrix...")

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=knn.classes_,
            yticklabels=knn.classes_)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()