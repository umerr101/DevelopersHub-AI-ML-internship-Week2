# 📉 Telco Customer Churn Prediction Project

## 1. What is this project?

### The Business Problem
For subscription-based businesses like telecom companies, losing a customer to a competitor (known as "Churn") is incredibly expensive. Retaining an existing customer is much cheaper than acquiring a new one. This project provides a way to identify **at-risk customers** *before* they leave, so the company's retention team can proactively offer them discounts or perks.

### What the System Does
This project takes raw customer data—such as demographics, billing details, and service subscriptions—and passes it through an automated Machine Learning pipeline. The output is a precise **Probability of Churn** for that specific customer.

## 2. Technical Architecture

We built an end-to-end Machine Learning Pipeline using Python and Scikit-learn. It consists of two main phases that are seamlessly wrapped into a single deliverable:

- **The Preprocessor (`ColumnTransformer`)**: Automatically cleans the raw data. It scales numeric values (like `MonthlyCharges`) and mathematically encodes categorical text (like `Contract="Month-to-month"`) so the AI can understand it.
- **The Brain (`Logistic Regression`)**: The predictive model. It was trained using `GridSearchCV` on thousands of historical records to perfectly recognize the behavioral patterns of people who cancel.

We packaged this entire intelligence into a single, production-ready file: `churn_pipeline.pkl`.

---

## 3. How to Test the Model

I have created a script called [test_inference.py](file:///c:/Users/Mr%20Laptop/OneDrive/Desktop/New%20folder/test_inference.py) in your workspace to let you easily test the model against different "fake" customer profiles.

### Step 1: Open the Test Script
Open `test_inference.py` in your code editor. 

### Step 2: Tweak the Customer Data
Inside the script, you will find a `new_customer` dictionary. You can change any of these values to see how it affects the churn probability. 

**Key fields to experiment with:**
- `Contract`: Try changing `"Month-to-month"` to `"Two year"`.
- `tenure`: Try changing it from `12` (months) to `72` (months).
- `InternetService`: Try `"Fiber optic"` vs `"DSL"`.
- `MonthlyCharges`: Try increasing the monthly bill to see if it increases the risk of churn.

### Step 3: Run the Script
Open your terminal in the `New folder` workspace and run the following command:
```bash
python test_inference.py
```

### Step 4: View the Results
The script will run the raw data through the `.pkl` pipeline and instantly output the results, looking something like this:

```text
--- Prediction Results ---
Customer will churn: NO
Probability of churn: 14.57%
```

**Here is a screenshot of the script running in the terminal:**

![Terminal Output](C:/Users/Mr Laptop/.gemini/antigravity-ide/brain/82a13c73-99a3-4a01-8292-4d72bb172bc4/terminal_screenshot.png)

*(Try making a customer with a Month-to-month contract, High monthly charges, and No tech support to see if you can get the Churn prediction to trigger as **YES**!)*
