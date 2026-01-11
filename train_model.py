import os 
import joblib 
import pandas as pd 
import numpy as np 

# ML utilities
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression


# Load Titanic dataset
titanic = pd.read_csv("titanic_passanger_data.csv")

# File names to save trained model and pipeline
MODEL = "model.pkl"
PIPELINE = "pipeline.pkl"


# Train model only if it does NOT already exist
if not os.path.exists(MODEL): 

    # Drop unnecessary columns
    titanic.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1, inplace=True)
    
    # Fill missing Age values with median
    titanic["Age"] = titanic["Age"].fillna(titanic["Age"].median())
    
    # Fill missing Fare values with median
    titanic["Fare"] = titanic["Fare"].fillna(titanic["Fare"].median())
    
    # Convert Gender into numeric form
    titanic["Sex"] = titanic["Sex"].map({"male": 1, "female": 0})
    
    # Target column (label)
    y = titanic["Survived"].copy()
    
    # Feature columns
    x = titanic.drop(["Survived"], axis=1)
    
    
    # Split data into training and testing sets
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, 
        test_size=0.2, 
        random_state=42, 
        stratify=y
    )
    
    # Save test data for later evaluation
    x_test.to_csv("testing_data.csv", index=False)
    
    
    # Function to build preprocessing pipeline
    def build_pipeline(num_att, cat_att):
    
        # Scale numerical features
        num_pipeline = Pipeline([
            ("num", StandardScaler())
        ])
        
        # One-hot encode categorical features
        cat_pipeline = Pipeline([
            ("cat", OneHotEncoder())
        ])
    
        # Combine both pipelines
        full_pipeline = ColumnTransformer([
            ("num", num_pipeline, num_att),
            ("cat", cat_pipeline, cat_att)
        ])
    
        return full_pipeline
        
    
    # Numerical and categorical columns
    num_att = x_train.drop(["Embarked"], axis=1).columns.tolist()
    cat_att = ["Embarked"]
    
    # Build and apply pipeline
    pipeline = build_pipeline(num_att, cat_att)
    titanic_prepared = pipeline.fit_transform(x_train)
    
    
    # Train Linear Regression model
    model = LinearRegression()
    model.fit(titanic_prepared, y_train)
    
    # Save model and pipeline
    joblib.dump(model, MODEL)
    joblib.dump(pipeline, PIPELINE)
    
    print("Model trained successfully!")

else:
    # If model already exists, do nothing
    pass
