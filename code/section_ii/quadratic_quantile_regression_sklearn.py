import pandas as pd
from random import uniform, normalvariate
from sklearn.linear_model import QuantileRegressor

# Learn more: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html

# Generate random data for y = 3x^2 + 20
# Desmos graph: https://www.desmos.com/calculator/doesy3llvy

def f(x):
    return 3 * x**2 + 20

rows = []

for i in range(1000):
    x = round(uniform(1, 20), 2)
    rows.append([x, round(f(x) + normalvariate(0, 50), 2)])

data = pd.DataFrame(columns=["x", "y"], data=rows)

# Input data, using x^2 as the input so the model is y = a*x^2 + b
X = data.iloc[:, 0].values
Y = data.iloc[:, 1].values
inputs = [[x ** 2] for x in X]

# Fit a curve with 80% of points under it
# alpha=0 turns off regularization so it matches the hill climbing example
fit = QuantileRegressor(quantile=.80, alpha=0).fit(inputs, Y)

a = fit.coef_[0]
b = fit.intercept_
print(a, b)

# Calculate percentage of points below curve
percent_under_curve = sum(Y <= (a * X ** 2 + b)) / len(Y)
print("Percent under curve: {0}".format(percent_under_curve))
