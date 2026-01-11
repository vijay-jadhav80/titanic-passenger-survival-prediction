from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

# Create Flask app
app = Flask(__name__)

# Home route (handles form + prediction)
@app.route("/", methods=["POST", "GET"])
def home():
    
    # Default prediction value (no result yet)
    prediction = None 
    
    # If user submits the form
    if request.method == "POST":
        
        # Get form values from HTML
        pclass = request.form["pclass"] 
        sex = request.form["sex"]
        age = request.form["age"]
        fare = request.form["fare"]
        sibsp = request.form["sibsp"]
        parch = request.form["parch"]
        embarked = request.form["embarked"]

        # Create dictionary in model format
        data = {
            "Pclass": [], "Sex": [], "Age": [], "SibSp": [], "Parch": [],
            "Fare": [], "Embarked_C": [], "Embarked_Q": [], "Embarked_S": []
        }

        # Add user inputs to dictionary
        data["Pclass"].append(pclass)
        data["Sex"].append(sex)
        data["Age"].append(age)
        data["SibSp"].append(sibsp)
        data["Parch"].append(parch)
        data["Fare"].append(fare)

        # One-hot encode Embarked column
        data["Embarked_C"].append(1 if embarked == "C" else 0)
        data["Embarked_Q"].append(1 if embarked == "Q" else 0)
        data["Embarked_S"].append(1 if embarked == "S" else 0)

        # Prediction function
        def fun_prediction(data):
            
            # Convert dictionary to DataFrame
            df = pd.DataFrame(data)
            
            # Load trained ML model
            model = joblib.load("model.pkl")
            
            # Predict survival
            pred = model.predict(df)

            # Convert prediction to 0 or 1
            binary_pred = np.round(pred).astype(int)
            prediction = binary_pred[0]
            
            return prediction 
        
        # Get prediction result
        prediction = fun_prediction(data)

        print(prediction)  # Debug output in terminal

        # Send prediction to HTML page
        return render_template("base.html", prediction=prediction)

    # If page is loaded normally (GET request)
    return render_template("base.html", prediction=prediction)


# About page route
@app.route("/about")
def about():
    return render_template("about.html")


# Contact page route
@app.route("/contact")
def contact():
    return render_template("contact.html")


# Run the Flask app
app.run(host="0.0.0.0", port=5000, debug=True)
