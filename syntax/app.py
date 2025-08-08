from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load model dan scaler
model = pickle.load(open('best_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_web', methods=['POST'])
def predict_web():
    data = request.form['data']
    input_data = np.array([float(i) for i in data.split(',')]).reshape(1, -1)
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    return render_template('index.html', prediction=prediction[0])

if __name__ == '__main__':
    app.run(debug=True)
