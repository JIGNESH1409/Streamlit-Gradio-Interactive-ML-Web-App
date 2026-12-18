import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

FEATURES = ["pclass", "sex", "age", "fare"]
TARGET = "survived"

# Load and prepare data
df = sns.load_dataset("titanic")[[TARGET] + FEATURES].dropna()
df["sex"] = (df["sex"] == "female").astype(int)

X = df[FEATURES]
y = df[TARGET]

# Train/test split (matching Project 04)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Decision Tree Classifier
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# Evaluate and save
acc = accuracy_score(y_test, model.predict(X_test))
print(f"Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)")

joblib.dump(model, "model.joblib")
print("Saved trained model to 'model.joblib'.")
