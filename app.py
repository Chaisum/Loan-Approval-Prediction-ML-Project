from flask import Flask, request, jsonify, render_template
import pandas as pd
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore')

# Import the logic we already built
from predict_interactive import train_model, predict_loan

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.config['TEMPLATES_AUTO_RELOAD'] = True

print("="*50)
print("Initializing Loan Prediction Web App...")
print("Training Random Forest model...")
model, encoders, scaler, num_cols, feature_cols, acc = train_model()
print(f"Model loaded successfully! Accuracy: {acc:.2%}")
print("="*50)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Format the user data as expected by our predict_loan function
        user_data = {
            'Gender': data.get('Gender', 'Male'),
            'Married': data.get('Married', 'No'),
            'Dependents': data.get('Dependents', '0'),
            'Education': data.get('Education', 'Graduate'),
            'Self_Employed': data.get('Self_Employed', 'No'),
            'ApplicantIncome': float(data.get('ApplicantIncome', 0)),
            'CoapplicantIncome': float(data.get('CoapplicantIncome', 0)),
            'LoanAmount': float(data.get('LoanAmount', 0)),
            'Loan_Amount_Term': float(data.get('Loan_Amount_Term', 360)),
            'Credit_History': float(data.get('Credit_History', 1)),
            'Property_Area': data.get('Property_Area', 'Urban')
        }
        
        # Predict using the pre-trained model
        prediction, proba = predict_loan(model, encoders, scaler, num_cols, feature_cols, user_data)
        
        return jsonify({
            'status': 'success',
            'prediction': int(prediction),
            'approval_probability': float(proba[1]),
            'rejection_probability': float(proba[0])
        })
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    # Ensure templates and static directories exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    app.run(debug=True, port=5000, use_reloader=True)
