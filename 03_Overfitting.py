import matplotlib.pyplot as plt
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

depths = list(range(1, 11))
train_acc = []
test_acc = []

for d in depths:
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=d,
        random_state=42
    )
    model.fit(X_train, y_train)
    train_acc.append(accuracy_score(y_train, model.predict(X_train)))
    test_acc.append(accuracy_score(y_test, model.predict(X_test)))

plt.figure(figsize=(10, 6))
plt.plot(depths, train_acc, marker="o", label="Training Accuracy")
plt.plot(depths, test_acc, marker="s", label="Testing Accuracy")
plt.xlabel("Tree Depth (max_depth)")
plt.ylabel("Accuracy")
plt.title("Training vs Testing Accuracy across Tree Depths")
plt.xticks(depths)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.show()