from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = load_iris()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

depths = [2, 3, 5, None]
test_accuracies = {}

for d in depths:
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=d,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    test_accuracies[d] = accuracy_score(y_test, y_pred)
    print(f"max_depth = {str(d):>4} | Test Accuracy: {test_accuracies[d]:.4f}")

best_depth = max(test_accuracies, key=test_accuracies.get)
print(f"\nBest max_depth: {best_depth} with Test Accuracy: {test_accuracies[best_depth]:.4f}")