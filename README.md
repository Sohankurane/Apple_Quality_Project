# Golden Harvesting: Apple Quality Prediction

## Project Overview
A machine learning-based web application to predict apple quality based on physical characteristics such as size, weight, sweetness, crunchiness, juiciness, ripeness, and acidity.

## Features
- Predicts apple quality (Good/Bad) with 90.87% accuracy
- User-friendly web interface built with Flask
- Trained on 4000+ apple samples
- Compares 4 ML algorithms: XGBoost, Random Forest, Decision Tree, Logistic Regression

## Technologies Used
- **Backend**: Python, Flask
- **Machine Learning**: Scikit-learn, XGBoost
- **Frontend**: HTML5, CSS3
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn

## Installation & Setup

### Prerequisites
- Python 3.13 or higher
- pip package manager

### Steps
1. Clone or download the project
2. Create virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
3. Install dependencies:
    pip install -r requirements.txt
4. Train the model (if needed):
     python train_model.py
5. Run the Flask application:
    python app.py
6. Open browser and navigate to: http://127.0.0.1:2000

Project Structure:
Apple_Quality_Project/
├── templates/              # HTML templates
│   ├── index.html
│   ├── inner-page.html
│   └── output.html
├── app.py                  # Flask application
├── train_model.py          # Model training script
├── apple_quality_relabeled.csv  # Dataset
├── xg.pkl                  # Trained XGBoost model
├── scaler.pkl              # Feature scaler
└── requirements.txt        # Dependencies

Model Performance
| Model               | Accuracy |
| ------------------- | -------- |
| XGBoost             | 90.87%   |
| Random Forest       | 88.50%   |
| Decision Tree       | 80.63%   |
| Logistic Regression | 75.00%   |

Usage
1. Navigate to home page

2. Click "Let's Check the Status"

3. Enter apple characteristics:
    Size (cm): 4-11
    Weight (grams): 100-250
    Sweetness: 1-10
    Crunchiness: 1-10
    Juiciness: 1-10
    Ripeness: 1-10
    Acidity (pH): 3-8

4. Click "Submit" to get prediction

Dataset:
    Source: Kaggle - Apple Quality Dataset
    Total samples: 4000
    Features: 7 (Size, Weight, Sweetness, Crunchiness, Juiciness, Ripeness, Acidity)
    Target: Quality (Good/Bad)

Team Members:
    Sohan Kurane

Project Guide:
    Vishal Pundilkar

College/University:
    D. Y. Patil Agriculture & Technical University, Talsande.

Date: February 2026