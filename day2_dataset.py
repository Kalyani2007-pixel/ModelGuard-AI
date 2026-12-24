import numpy as np
import pandas as pd
#Step 1:Generate repeatable random data
np.random.seed(42)
#step 2:Number of customers
n = 1000
#step 3: Create customer information
age = np.random.randint(18,65,n)
monthly_income = np.random.randint(15000,150000,n)
website_visits = np.random.randint(1,30,n)
time_on_site = np.random.randint(1,60,n)
previous_purchases = np.random.randint(0,15,n)
#step 4:Calculate purchase probability
score = (
    -3
    +0.08 * website_visits
    +0.12 * previous_purchases
    +0.025 * time_on_site
    +0.00001 * monthly_income
    -0.015 * age
) 

purchase_probability = 1/(1+np.exp(-score))
#Step 5: Generate purchase labels
purchased = np.random.binomial(
    1,purchase_probability
)
#Step 6:Create a DataFrame
df = pd.DataFrame({
    "Age": age,
    "Monthly_Income": monthly_income,
    "Website_Visits": website_visits,
    "Time_On_Site": time_on_site,
    "Previous_Purchases": previous_purchases,
    "Purchased": purchased
})
#step 7: Save the dataset
df.to_csv("data/customer_training.csv",index=False)
print("Dataset created successfully!")
#step 8 :Display the first five rows
print("\nFirst five rows:")
print(df.head())

# Step 9: Display dataset information
print("\nDataset information:")
print(df.info())

# Step 10: Display statistical summary
print("\nStatistical summary:")
print(df.describe())

# Step 11: Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Step 12: Check purchase distribution
print("\nPurchase distribution:")
print(df["Purchased"].value_counts())
