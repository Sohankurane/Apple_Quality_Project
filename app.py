from flask import Flask, render_template, request
import pickle
import numpy as np

# Initialize Flask app
app = Flask(__name__, template_folder='templates')

# Load the saved model and scaler
try:
    with open('xg.pkl', 'rb') as file:
        model = pickle.load(file)
    
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
    
    print("✅ Model and Scaler loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    scaler = None

# Route for home page
@app.route('/')
def home():
    return render_template('index.html')

# Route for prediction page
@app.route('/predict_page')
def predict_page():
    return render_template('inner-page.html')

# Route for handling prediction
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        size = float(request.form['size'])
        weight = float(request.form['weight'])
        sweetness = float(request.form['sweetness'])
        crunchiness = float(request.form['crunchiness'])
        juiciness = float(request.form['juiciness'])
        ripeness = float(request.form['ripeness'])
        acidity = float(request.form['acidity'])
        
        # Create input array
        input_data = np.array([[size, weight, sweetness, crunchiness, juiciness, ripeness, acidity]])
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)
        
        # Determine result (FIXED: 0 = Good, 1 = Bad)
        if prediction[0] == 1:  # 1 = Good, 0 = Bad
            result = "Good Quality"
            result_class = "good"
        else:
            result = "Bad Quality"
            result_class = "bad"
        
        # Render output page with results
        return render_template('output.html', 
                             result=result,
                             result_class=result_class,
                             size=size,
                             weight=weight,
                             sweetness=sweetness,
                             crunchiness=crunchiness,
                             juiciness=juiciness,
                             ripeness=ripeness,
                             acidity=acidity)
    
    except Exception as e:
        return render_template('output.html', 
                             result=f"Error: {str(e)}",
                             result_class="error")

# Run the app
if __name__ == '__main__':
    app.run(debug=True, port=2000)
