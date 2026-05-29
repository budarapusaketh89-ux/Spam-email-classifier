from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    message = request.form['message']

    transformed_message = vectorizer.transform([message])

    prediction = model.predict(transformed_message)

    result = "Spam" if prediction[0] == 1 else "Not Spam"

    return render_template(
        "index.html",
        prediction=result,
        message=message
    )
if __name__ == "__main__":
    app.run(debug=True)