from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model and transformer
with open('Sentiment-Prediction-Model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('Transformer.pkl', 'rb') as transformer_file:
    transformer = pickle.load(transformer_file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    review = request.form['review']
    transformed_review = transformer.transform([review])
    prediction = model.predict(transformed_review)[0]

    if prediction == 0:
        sentiment = "Negative  Intent😞 "
        color = "red"
    elif prediction == 1:
        sentiment = "Neutral Intent 😐"
        color = "blue"
    else:
        sentiment = "😀 Positive Intent"
        color = "green"

    return render_template('index.html', sentiment=sentiment, color=color, review=review)

if __name__ == '__main__':
    app.run(debug=True)
