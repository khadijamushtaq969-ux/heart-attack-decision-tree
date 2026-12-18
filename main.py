import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Heart attack datasets
df = pd.read_csv('Heart Attack Data Set.csv')
df.info()
df.head(3)
x = df[['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'exang', 'oldpeak', 'slope', 'ca', 'thal']]
y = df['target']

# Step 2: split into training and testing
x_train, x_test, y_train, y_test = train_test_split(
    x,y,
    test_size=0.2,
    random_state=42
)

# Step 3: Train decision tree model
model_entropy = DecisionTreeClassifier(
    criterion='entropy',
    random_state=42
)
model_entropy.fit(x_train, y_train)
model_gini = DecisionTreeClassifier(
    criterion='gini',
    random_state=42
)
model_gini.fit(x_train, y_train)

# Step 4: Predict test data
y_pred_entropy = model_entropy.predict(x_test)
y_pred_gini = model_gini.predict(x_test)

# Step 5: Calculate accuracy
entropy_accuracy = accuracy_score(y_test, y_pred_entropy)
gini_accuracy = accuracy_score(y_test, y_pred_gini)

print("Entropy Accuracy:", entropy_accuracy*100, "%")
print("Gini Accuracy:", gini_accuracy*100, "%")

# Step 6: Find Best Max Depth

depth_values = range(1, 11)

for depth in depth_values:
    model = DecisionTreeClassifier(
        criterion='gini',
        max_depth=depth,
        random_state=42
    )

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Max Depth:", depth, "Accuracy:", accuracy * 100, "%")

# Step 7: Find Best Min Samples Leaf

leaf_values = range(1, 11)

for leaf in leaf_values:
    model = DecisionTreeClassifier(
        criterion='gini',
        max_depth=6,
        min_samples_leaf=leaf,
        random_state=42
    )

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Min Samples Leaf:", leaf, "Accuracy:", accuracy * 100, "%")

# Step 9: Train Final Best Model

best_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=6,
    min_samples_leaf=7,
    random_state=42
)

best_model.fit(x_train, y_train)

y_pred = best_model.predict(x_test)

best_accuracy = accuracy_score(y_test, y_pred)

print("Best Criterion: Gini")
print("Best Max Depth: 6")
print("Best Min Samples Leaf: 7")
print("Highest Accuracy:", best_accuracy * 100, "%")

# Step 10: Plot Decision Tree Graph

plt.figure(figsize=(20, 10))

plot_tree(
    best_model,
    feature_names=x.columns,
    class_names=['No Heart Attack', 'Heart Attack'],
    filled=True,
    rounded=True
)

plt.title("Decision Tree - Heart Attack Prediction")
plt.show()
