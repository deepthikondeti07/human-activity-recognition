# Human Activity Recognition Web Application

A beginner-friendly ML + web application using Python, scikit-learn, Flask, HTML, CSS and JavaScript.

## Features
- Trains a Random Forest classifier on the real UCI HAR smartphone dataset.
- Displays measured test accuracy and dataset statistics.
- Selects held-out test examples and displays predicted activity, model confidence, actual label and whether the prediction matches.
- Uses a Flask REST API to connect the frontend to the ML model.

## Run on Windows

Open this folder in VS Code. In its terminal run:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```

The first training run needs internet access to download the dataset and may take a few minutes. After the model is trained, open `http://127.0.0.1:5000` in your browser.

Run `python train_model.py` only when you need to train the model again. In another terminal, keep `python app.py` running while you use the website.

## Important
This demo uses stored rows from the real test set, not live sensor readings from your own phone. The reported accuracy is calculated on a held-out split. For a rigorous research result, use the dataset's official subject-separated train/test split and document the exact evaluation method. Model confidence is not a guarantee of correctness.

## Dataset
UCI Human Activity Recognition Using Smartphones:
https://archive.ics.uci.edu/dataset/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones

Please cite the dataset in your case study:
Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). Human Activity Recognition Using Smartphones. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K
