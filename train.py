import pandas as pd
import joblib

df=pd.read_csv("data.csv" )

from sklearn.linear_model import LinearRegression

x=df[['hours']]
y=df['marks']

model=LinearRegression()

model.fit(x,y)

joblib.dump(model,"model.pkl")

print("Model Trained Sucessfully")

