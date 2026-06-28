import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
df=pd.read_csv("data.csv")
print(df.head(10))
X=df.drop("price", axis=1)
y=df["price"]
X=pd.get_dummies(X,drop_first=True)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)
accuracy=model.score(X_test,y_test)
print("\nModel Accuracy(R²):",accuracy)
prediction=model.predict(X_test)
print("\nActual Price:",y_test.iloc[0])
print("Predicted Price:",prediction[0])