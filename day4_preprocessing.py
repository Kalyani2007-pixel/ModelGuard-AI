import pandas as pd
import numpy as np
df  = pd.read_csv("data/customer_training.csv")
print("Original Dataset:")
print(df.head())
#Create sample City column
rng = np.random.default_rng(42)
df["City"] = rng.choice(
    ["Hyderabad","Mumbai","Vadodara"],
    size = len(df)
)
#create missing values for practice
df.loc[0:9,"Age"] = np.nan 
df.loc[10:19,"Monthly_Income"] = np.nan
df.loc[20:29,"City"] = np.nan
print("\nMissing values befor cleaning:")
print(df.isnull().sum())
#Fill missing numerical values with median
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Monthly_Income"] = df["Monthly_Income"].fillna(
    df["Monthly_Income"].median()
)
#Fill missing categorical values with mode
df["City"] = df["City"].fillna(
    df["City"].mode()[0]
)
print("\nMissing values after cleaning:")
print(df.isnull().sum())
#Check duplicate rows
print("\nDuplicate rows before removal:")
print(df.duplicated().sum())
#Remove duplicate rows
df = df.drop_duplicates()
#check duplicates after removal
print("\nDuplicate rows after removal:")
print(df.duplicated().sum())
print("\nDataset shape after removing duplicates:")
print(df.shape)
#Add one duplicate row for practice
df = pd.concat([df,df.iloc[[0]]],ignore_index=True)
print("Shape after adding duplicate:",df.shape)
#check duplicates
print("\nDuplicate rows before removal:")
print(df.duplicated().sum())
#Remove duplicates
df = df.drop_duplicates()
print("\nDuplicate rows after removal:")
print(df.duplicated().sum())
print("\nFinal dataset shape:")
print(df.shape)
#Outlier detection using IQR
Q1 = df["Monthly_Income"].quantile(0.25)
Q3 = df["Monthly_Income"].quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 1.5 * IQR 
upper_limit = Q3 + 1.5 * IQR 
outliers = df[
    (df["Monthly_Income"] < lower_limit) |
    (df["Monthly_Income"] > upper_limit)
]
print("\nOutlier Detection:")
print("Q1:",Q1)
print("Q3:", Q3)
print("IQR:",IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)
print("Number of outliers:",len(outliers))
#Test with an artifical extreme value
test_df = df.copy()
test_df.loc[len(test_df)] = [
    25,1000000,10,15,3,1,"Hyderabad"
]
test_outliers = test_df[
    (test_df["Monthly_Income"] < lower_limit) |
    (test_df["Monthly_Income"] < upper_limit)
]
print("\nOutliers after adding extrme income:")
print(len(test_outliers))

from sklearn.model_selection import train_test_split
#Separate features and traget
X = df.drop("Purchased", axis=1)
y = df["Purchased"]
#Split dataset
X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("\nTrain-Test Split:")
print("X_train:",X_train.shape)
print("X_test:",X_test.shape)
print("y_train:",y_train.shape)
print("y_test:",y_test.shape)
#One-Hot Encoding
X_train = pd.get_dummies(
    X_train,
    columns=["City"],
    dtype=int
)
X_test = pd.get_dummies(
    X_test,
    columns=["City"],
    dtype=int
)
#Align test columns with training columns
X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)
print("\nAfter One-Hot Encoding:")
print("Training columns:")
print(X_train.columns.tolist())
print("\nX_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("\nFirst five training rows:")
print(X_train.head())
from sklearn.preprocessing import StandardScaler
# Create StandardScaler
scaler = StandardScaler()
# Fit and transform training data
X_train_scaled = scaler.fit_transform(X_train)
# Transform testing data
X_test_scaled = scaler.transform(X_test)
print("\nAfter Feature Scaling:")
print("X_train_scaled shape:", X_train_scaled.shape)
print("X_test_scaled shape:", X_test_scaled.shape)
print("\nFirst five scaled training rows:")
print(X_train_scaled[:5])
# Save processed training dataset
processed_df = X_train.copy()
processed_df["Purchased"] = y_train
processed_df.to_csv(
    "data/processed_training.csv",
    index=False
)
print("\nProcessed dataset saved successfully!")
print("Final processed shape:", processed_df.shape)