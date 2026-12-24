import pandas as pd
#Load our customer dataset
df = pd.read_csv("data/customer_training.csv")
#Display first five rows
print(df.head())
print("Number of rows and columns:")
print(df.shape)
print("\nColumn names:")
print(df.columns)
print("\nDataset information:")
df.info()
print("\nMissing values in each column:")
print(df.isnull().sum())
duplicate_count = df.duplicated().sum()
print("Total duplicate records:", duplicate_count)
print("\nAverage customer age:")
print(df["Age"].mean())
print("\nAverage monthly income:")
print(df["Monthly_Income"].mean())
print("\nMaximum customer age:")
print(df["Age"].max())
print("\nMinimun customer age:")
print(df["Age"].min())
print("\nAverage website visits:")
print(df["Website_Visits"].mean()) 
import matplotlib.pyplot as plt
import seaborn  as sns
plt.figure(figsize=(8,5))
sns.histplot(data=df,x="Age",bins=15,kde=True)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.show()
plt.figure(figsize=(7,5))
sns.countplot(data=df,x = "Purchased")
plt.title("Purchase Distribution")
plt.xlabel("Purchase (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.show()
plt.figure(figsize=(8,5))
sns.histplot(data=df,x="Monthly_Income",bins=20,kde=True)
plt.title("Monthly Income Distribution")
plt.xlabel("Monthly Income")
plt.ylabel("Number of Customers")
plt.show()
#website visits and purchase
plt.figure(figsize=(8,5))
sns.boxplot(
    data=df,
    x="Purchased",
    y="Website_Visits"
)
plt.title("Website Visits vs Purchase")
plt.xlabel("Purchased")
plt.ylabel("Website Visits")
plt.show()
#Correlation Heatmap
plt.figure(figsize=(10, 7))
correlation = df.corr(numeric_only=True)
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Customer Data Correlation")
plt.show()
#Save your graphs 
plt.savefig("data/age_distribution.png")
plt.show()