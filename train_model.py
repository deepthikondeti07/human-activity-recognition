
import os
import json
import urllib.request
import zipfile
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Create folders
os.makedirs("model", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Download the real UCI HAR dataset
url = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
zip_path = "data/har_dataset.zip"
inner_zip_path = "data/UCI HAR Dataset.zip"


def find_dataset_folder():
    for root, dirs, _ in os.walk("data"):
        if "train" in dirs and "test" in dirs:
            return root
    return None


if not os.path.exists(zip_path):
    print("Downloading HAR dataset...")
    urllib.request.urlretrieve(url, zip_path)
    print("Download completed!")

# Some downloads contain the real archive as a nested zip file, while older/stale
# local copies may only include the nested archive name without extracting it.
print("Extracting dataset...")
folder = find_dataset_folder()

if folder is None:
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        names = zip_ref.namelist()
        inner_zip = next((name for name in names if name.lower().endswith(".zip") and "uci har dataset" in name.lower()), None)

        if inner_zip:
            zip_ref.extract(inner_zip, "data")
            if not os.path.exists(inner_zip_path):
                raise FileNotFoundError("Expected dataset archive was not extracted correctly.")
        else:
            zip_ref.extractall("data")

    if os.path.exists(inner_zip_path) and not find_dataset_folder():
        with zipfile.ZipFile(inner_zip_path, "r") as zip_ref:
            zip_ref.extractall("data")

    folder = find_dataset_folder()

if folder is None:
    raise FileNotFoundError("Dataset folder not found. Delete stale files in data/ and rerun the script.")

print("Dataset folder:", folder)

# Read the official training data
X_train = pd.read_csv(
    folder + "/train/X_train.txt",
    sep=r"\s+", header=None
)

y_train = pd.read_csv(
    folder + "/train/y_train.txt",
    sep=r"\s+", header=None
).iloc[:, 0]

# Read the official testing data
X_test = pd.read_csv(
    folder + "/test/X_test.txt",
    sep=r"\s+", header=None
)

y_test = pd.read_csv(
    folder + "/test/y_test.txt",
    sep=r"\s+", header=None
).iloc[:, 0]

# Activity names
activities = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING"
}

y_train = y_train.map(activities)
y_test = y_test.map(activities)

# Train Random Forest model
print("Training machine learning model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Test model performance
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\nModel training completed!")
print("Test Accuracy:", round(accuracy * 100, 2), "%")
print(classification_report(y_test, predictions))

# Save trained model
joblib.dump(model, "model/har_model.pkl")

# Save test examples for the website
samples = []

for i in range(min(12, len(X_test))):
    samples.append({
        "features": X_test.iloc[i].tolist(),
        "actual": str(y_test.iloc[i])
    })

with open("model/samples.json", "w") as f:
    json.dump(samples, f)

# Save model analysis
metrics = {
    "accuracy": round(float(accuracy) * 100, 2),
    "total_samples": 10299,
    "features": 561,
    "activities": list(activities.values())
}

with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nAll model files saved successfully!")
