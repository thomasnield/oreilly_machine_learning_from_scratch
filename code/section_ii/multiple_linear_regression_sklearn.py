import pandas as pd
from sklearn.linear_model import LinearRegression

# Learn more: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html

# Import points
points = pd.read_csv("https://bit.ly/2X1HWH7")

# grab independent variable columns "x1" and "x2"
x = points.iloc[:, 0:2].values

# grab dependent variable column "y"
y = points.iloc[:, 2].values

# Plain ordinary least squares
fit = LinearRegression().fit(x, y)

# Print the model y = b0 + b1*x1 + b2*x2
b1, b2 = fit.coef_
b0 = fit.intercept_
print("y = {0} + {1}x1 + {2}x2".format(b0, b1, b2))

# Predict a new "y" value for x1 = 2, x2 = 15
print("x1 = 2, x2 = 15, y = {0}".format(fit.predict([[2, 15]])))
