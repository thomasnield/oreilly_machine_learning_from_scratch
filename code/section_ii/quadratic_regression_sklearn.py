import pandas as pd
from random import uniform, normalvariate
from sklearn.linear_model import LinearRegression

# Learn more: https://scikit-learn.org/stable/modules/linear_model.html#polynomial-regression-extending-linear-models-with-basis-functions

# Generate random data around y = 4(x-3)^2 + 50
# Desmos Graph: https://www.desmos.com/calculator/cdk3tndz6d

def f(x):
    return 4 * (x - 3) ** 2 + 50

rows = []

for i in range(1000):
    x = round(uniform(1, 20), 2)
    rows.append([x, round(f(x) + normalvariate(0, 50), 2)])

data = pd.DataFrame(columns=["x", "y"], data=rows)

# Input data, with an extra x^2 column so a linear regression can fit a curve
X = data.iloc[:, 0].values
Y = data.iloc[:, 1].values
inputs = [[x, x ** 2] for x in X]

# Fit y = a2*x^2 + a1*x + a0
fit = LinearRegression().fit(inputs, Y)
a1, a2 = fit.coef_
a0 = fit.intercept_

# Convert to the f(x) = a(x-b)^2 + c form used in the hill climbing example
a = a2
b = -a1 / (2 * a2)
c = a0 - a1 ** 2 / (4 * a2)

print(a, b, c)
