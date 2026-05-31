# Train Document Classifier

A small Flask web app for collecting labeled documents, training a text classifier, and classifying new text. The app uses SQLite for storage and saves the trained model on disk.

## Features

- Add labeled training documents through the browser
- Train a document classifier from stored SQL data
- Classify new text with probability ranking
- View document counts and label distribution

## Tech Stack

- Python
- Flask
- HTML, CSS, JavaScript
- SQLite
- scikit-learn

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python app.py
```

4. Open `http://127.0.0.1:5000` in your browser.

## How It Works

1. Add a few labeled documents, such as `invoice`, `report`, or `contract`.
2. Train the model from the saved SQL records.
3. Paste new text into the classifier and get a predicted label.

The SQLite database is created automatically in `data/documents.db`, and the trained model is saved in `data/document_classifier.joblib`.
