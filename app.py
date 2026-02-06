"""
Flask Web Application for Stock Market Trend Prediction
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
MODEL_PATH = 'models/best_model.pkl'
model = None

def load_model():
    """Load the pre-trained model"""
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully!")
    else:
        print("Warning: Model file not found. Please run train.py first.")

# Load model when app starts
load_model()

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded. Please train the model first using train.py'
            })
        
        # Get input data from request
        data = request.get_json()
        
        # Extract features
        open_price = float(data.get('open', 0))
        high_price = float(data.get('high', 0))
        low_price = float(data.get('low', 0))
        volume = float(data.get('volume', 0))
        
        # Calculate price range
        price_range = high_price - low_price
        
        # Create feature array
        features = np.array([[open_price, high_price, low_price, volume, price_range]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Return prediction result
        return jsonify({
            'success': True,
            'predicted_close': round(prediction, 2),
            'message': 'Prediction successful!'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'model_loaded': model is not None
    })

if __name__ == '__main__':
    print("="*60)
    print("Stock Market Trend Predictor - Web Application")
    print("="*60)
    print("\nServer starting...")
    print("Open your browser and visit: http://localhost:5000")
    print("\nPress CTRL+C to stop the server")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
