import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.ensemble import RandomForestClassifier
import graphviz # Needed for tree visualization

# --- 0. Data Loading and Preparation ---

# 🚨 Update the filename and target column name here!
FILE_PATH = 'heart.csv'
TARGET_COLUMN = 'target'

# Load the data
try:
    df = pd.read_csv(FILE_PATH)
except FileNotFoundError:
    print(f"Error: File not found at {FILE_PATH}. Please check the path and filename.")
    exit()

# Define Features (X) and Target (y)
X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# Handle Categorical Data (One-Hot Encoding)
X = pd.get_dummies(X, drop_first=True)

# Split the Data (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print(f"Data Loaded. Training set size: {X_train.shape[0]} samples.")
print("-" * 50)


# --- Task 1: Train a Decision Tree Classifier and visualize the tree ---

# Train the unconstrained model
dt_classifier = DecisionTreeClassifier(random_state=42)
dt_classifier.fit(X_train, y_train)

dt_train_acc = dt_classifier.score(X_train, y_train)
dt_test_acc = dt_classifier.score(X_test, y_test)

print("Task 1: Decision Tree Training")
print(f"Initial DT Train Accuracy (Unconstrained): {dt_train_acc:.4f}")
print(f"Initial DT Test Accuracy (Unconstrained): {dt_test_acc:.4f}")

# Visualization (We'll limit the depth to 3 for readability)
print("\nVisualizing Decision Tree (Max Depth 3 for clarity)...")
limited_dt = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)

dot_data = export_graphviz(
    limited_dt,
    out_file=None,
    feature_names=X.columns.tolist(),
    class_names=['Class 0', 'Class 1'], # Update class names if needed
    filled=True, rounded=True,
    special_characters=True
)

graph = graphviz.Source(dot_data)
# graph # Uncomment this line in Jupyter/Colab to display the graph
# print("Graphviz DOT data generated.") # For console environments
print("-" * 50)


# --- Task 2: Analyze overfitting and control tree depth ---

print("Task 2: Analyzing Overfitting and Controlling Depth")

# Test a range of max_depth values
max_depths = range(1, 15)
train_scores, test_scores = [], []
best_test_score = 0
optimal_depth = 0

for depth in max_depths:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_train, y_train)
    train_score = dt.score(X_train, y_train)
    test_score = dt.score(X_test, y_test)
    train_scores.append(train_score)
    test_scores.append(test_score)

    if test_score > best_test_score:
        best_test_score = test_score
        optimal_depth = depth

print(f"Optimal DT depth found: {optimal_depth} (Test Score: {best_test_score:.4f})")

# Plotting the results
plt.figure(figsize=(10, 6))
plt.plot(max_depths, train_scores, label='Train Accuracy', marker='o')
plt.plot(max_depths, test_scores, label='Test Accuracy', marker='o')
plt.axvline(x=optimal_depth, color='r', linestyle='--', label=f'Optimal Depth ({optimal_depth})')
plt.title('Decision Tree Accuracy vs. Max Depth')
plt.xlabel('Max Depth')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Retrain the optimal DT for comparison later
dt_optimal = DecisionTreeClassifier(max_depth=optimal_depth, random_state=42)
dt_optimal.fit(X_train, y_train)
print("-" * 50)


# --- Task 3: Train a Random Forest and compare accuracy ---

print("Task 3: Random Forest Training and Comparison")

# Train the Random Forest model
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_classifier.fit(X_train, y_train)

# Evaluate
rf_train_acc = rf_classifier.score(X_train, y_train)
rf_test_acc = rf_classifier.score(X_test, y_test)

print(f"Random Forest Train Accuracy: {rf_train_acc:.4f}")
print(f"Random Forest Test Accuracy:  {rf_test_acc:.4f}")

# Comparison
print("\n--- Accuracy Comparison (Test Set) ---")
print(f"Optimal Decision Tree Test Accuracy: {dt_optimal.score(X_test, y_test):.4f}")
print(f"Random Forest Test Accuracy:         {rf_test_acc:.4f}")
print("-" * 50)


# --- Task 4: Interpret feature importances ---

print("Task 4: Feature Importances (from Random Forest)")

# Extract importances
importances = rf_classifier.feature_importances_
feature_names = X.columns.tolist()

# Create a DataFrame and sort
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print(feature_importance_df.head(10))

# Plot the top features
plt.figure(figsize=(12, 7))
plt.barh(feature_importance_df['Feature'][:10], feature_importance_df['Importance'][:10], color='skyblue')
plt.title('Top 10 Feature Importances (Random Forest)')
plt.xlabel('Importance Score')
plt.gca().invert_yaxis()
plt.show()
print("-" * 50)


# --- Task 5: Evaluate using cross-validation ---

print("Task 5: Evaluating with Cross-Validation (Random Forest)")

# Use 5-fold cross-validation on the full dataset (X, y)
cv_scores = cross_val_score(
    rf_classifier,
    X, y,
    cv=5, # Number of folds
    scoring='accuracy',
    n_jobs=-1 # Use all available cores
)

print(f"Cross-Validation Scores (5 folds): {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f}")
print(f"Standard Deviation of CV Accuracy: {cv_scores.std():.4f}")
print("-" * 50)
print("Task Complete!")