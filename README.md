# Spam Email Classifier

A machine learning web application that classifies text messages as spam or legitimate using TF-IDF feature extraction and Logistic Regression.

## Features

- Classify user-entered messages through a web interface
- Convert text into numerical features using TF-IDF
- Generate predictions using a trained machine learning model
- Serve the application through Flask

## Tech Stack

- Python
- Flask
- Scikit-learn
- TF-IDF
- Logistic Regression
- HTML, CSS, JavaScript

## Project Structure

```text
Spam-email-classifier/
├── app.py
├── main.py
├── model.pkl
├── vectorizer.pkl
├── spam.csv
├── static/
├── templates/
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/budarapusaketh89-ux/Spam-email-classifier.git
cd Spam-email-classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Install Flask, Pandas, and Scikit-learn in versions compatible with the saved model and vectorizer. If a `requirements.txt` is available, use:

```bash
pip install -r requirements.txt
```

### 4. Run the application

Check `app.py` to confirm the Flask entry point, then run:

```bash
python app.py
```

Open the local URL printed by Flask in your browser.

## Model Evaluation

Add verified test-set metrics here after evaluating the trained model. Do not treat training accuracy as test accuracy.

## Future Improvements

- Add a confusion matrix and precision, recall, and F1-score
- Improve input validation and error handling
- Deploy the application
- Add automated tests

## Disclaimer

This project is intended for educational and demonstration purposes.
