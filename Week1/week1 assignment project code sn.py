import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from google.colab import files
from sklearn.preprocessing import LabelEncoder
df=pd.read_csv("Titanic-Dataset.csv")
print(df.head(10))
print(df.info())
print(df.describe())
df["Age"]=df["Age"].fillna(df["Age"].median())
df["Fare"]=df["Fare"].fillna(df["Fare"].mean())
df["Embarked"]=df["Embarked"].fillna(df["Embarked"].mode()[0])
df=df.drop("Cabin",axis=1)
le=LabelEncoder()
df["Sex"]=le.fit_transform(df["Sex"])
df=pd.get_dummies(df,columns=["Embarked"])
plt.figure(figsize=(8,5))
sns.histplot(df["Age"],bins=30,kde=True)
plt.xlabel("Age")
plt.ylabel("Count")
plt.title("Age Distribution")
plt.show()
df.to_csv("Titanic_Cleaned.csv",index=False)
files.download("Titanic_Cleaned.csv")