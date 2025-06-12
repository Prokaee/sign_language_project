import numpy as np
from dimensionality_reduction import apply_pca
from sklearn.model_selection import train_test_split
from dimensionality_reduction import flatten_images
from dataset import SignLangDataset
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# load the preprocessed dataset
print("loading the preprocessed data...")
preprocessed_dataset = np.load("preprocessed_data.npz")
X = preprocessed_dataset["X"] # images (flattened)
y = preprocessed_dataset["y"] # labels

#preprocessed_dataset = SignLangDataset(csv_file="labels.csv", root_dir="sign_lang_train")
#X, y = flatten_images(preprocessed_dataset)

# apply PCA
print("applying pca...")
X_reduced, _ = apply_pca(X, n_components=50)
print(f"PCA reduced shape: {X_reduced.shape}")

# Train-Test-Split
X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, stratify=y)

# apply decision tree
#clf = DecisionTreeClassifier(max_depth=20, random_state=42)
clf = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight='balanced')
clf.fit(X_train, y_train)

# evaluate the results
y_pred = clf.predict(X_test)
print("Classification report (test-data):\n", classification_report(y_test, y_pred, zero_division=0))

print("summary:")
train_accuracy = clf.score(X_train, y_train)
print(f"Train-Accuracy: {train_accuracy:.2f}")

test_accuracy = clf.score(X_test, y_test)
print(f"Test-Accuracy: {test_accuracy:.2f}")