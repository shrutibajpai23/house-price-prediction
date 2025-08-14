import pandas as pd 
import numpy as np
from sklearn.datasets import fetch_california_housing 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score 

#load dataset 
housing_data = fetch_california_housing(as_frame=True)

#create dataframe 
df = housing_data.frame

print("california housing data: \n", df.head())

#separating features and target 
x = df.drop('MedHouseVal',axis=1)
y = df['MedHouseVal']

#split dataset into training and testing 
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#train linear regression model
model = LinearRegression()
model.fit(x_train, y_train)

#make predictions on test set 
y_pred = model.predict(x_test)

#evaluate model 
mse = mean_squared_error(y_test, y_pred) #squared difference between actual and predicted houseprice
r2 = r2_score(y_test, y_pred) #proportion of variance explained by the model

print("mean squared error: \n", mse)
print("R2 score: \n", r2)
print("model coefficients: \n", model.coef_)
print("model intercept: \n", model.intercept_)

coef_df = pd.DataFrame(model.coef_, index=x.columns, columns=['Coefficient'])

print("coefficients for each feature: \n", coef_df)

#test model with new data 
new_data = pd.DataFrame({
    'MedInc': [5],
    'HouseAge': [30],
    'AveRooms': [6],
    'AveBedrms': [1.5],
    'Population': [1000],
    'AveOccup': [3],
    'Latitude': [34.05],
    'Longitude': [-118.25]
})

predcited_price = model.predict(new_data)
print(f"\n\n predicted house price : ${predcited_price[0]:.2f}")
