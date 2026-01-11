#  Titanic Survival Prediction (Machine Learning + Flask)

This is an end-to-end Machine Learning web application that predicts whether a Titanic passenger would 
**survive or not** 
based on personal and travel details.

The project is built using:
- Python
- Pandas & NumPy
- Scikit-learn
- Flask
- Tailwind CSS
- Titanic Dataset

---

##  Project Features
- Simple and clean web interface
- Predicts passenger survival
- Uses real Titanic dataset
- Machine Learning model training
- Flask backend
- Tailwind CSS UI

---

##  How This Application Works
1. Titanic dataset is loaded
2. Missing values are handled
3. Features are processed using pipelines
4. A Machine Learning model is trained
5. The model is saved as `model.pkl`
6. Flask loads the trained model
7. User enters passenger details
8. The model predicts survival
9. Result is shown on the web page

---

##  Input Features Used
- Passenger Class (1st / 2nd / 3rd)
- Gender
- Age
- Ticket Fare
- Siblings / Spouse
- Parents / Children
- Port of Embarkation

---

##  How to Run This Project on Your PC

### Step 1: Download the Project
- Click **Code → Download ZIP**
- Extract the ZIP file

### Step 2: Open Project Folder
Open the extracted folder in:
- VS Code
- PyCharm
- Any Code Editor

### Step 3: Install Required Modules
Open terminal / command prompt and run:


-pip install numpy
-pip install pandas
-pip install scikit-learn
-pip install flask
-pip install joblib


### Step 4: Train the Model
Run this file first:

This will create:
- `model.pkl`
- `pipeline.pkl`

### Step 5: Run the Web App

### Step 6: Open in Browser
Open this URL:
Now you can use the application 

---

Now you can use the application 

---

## Project Structure

Titanic-ML/
│
├── train_model.py
├── main.py
├── model.pkl
├── pipeline.pkl
├── titanic_passanger_data.csv
│
├── templates/
│ ├── base.html
│ ├── about.html
│ └── contact.html
│
└── README.md


---

## ❗ Common Errors & Fix
| Error | Solution |
|------|----------|
| Module not found | Install using pip |
| model.pkl missing | Run train_model.py |
| Flask not running | Check Python version |
| Page not loading | Check port number |

---

## 🎯 Purpose of This Project
This project is created for:
- Learning Machine Learning
- Understanding Flask
- Working with real datasets
- Creating end-to-end ML apps
- Portfolio & practice

---

##  Author
Created by **You**  
For learning & practice purposes.