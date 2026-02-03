from sklearn.datasets import load_iris
import pandas as pd

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Convert to DataFrame for clarity
df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y

print(df.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.ensemble import RandomForestClassifier

# Initialize model
forest = RandomForestClassifier(
    n_estimators=200,   # number of trees
    max_depth=5,        # limit depth
    random_state=42,
    n_jobs=-1           # use all CPU cores
)

# Train
forest.fit(X_train, y_train)
from sklearn.metrics import accuracy_score, classification_report

y_pred = forest.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

param_dist = {
    'n_estimators': randint(100, 500),
    'max_depth': randint(3, 20),
    'min_samples_split': randint(2, 10),
    'min_samples_leaf': randint(1, 5),
    'max_features': ['sqrt', 'log2']
}

random_search = RandomizedSearchCV(
    forest,
    param_distributions=param_dist,
    n_iter=20,
    cv=3,
    n_jobs=-1,
    random_state=42,
    verbose=2
)

random_search.fit(X_train, y_train)

print("Best Parameters:", random_search.best_params_)
import matplotlib.pyplot as plt

importances = forest.feature_importances_
feature_names = iris.feature_names

plt.barh(feature_names, importances)
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.show()
import joblib

# Save model
joblib.dump(forest, "iris_random_forest.pkl")

# Load model later
model = joblib.load("iris_random_forest.pkl")