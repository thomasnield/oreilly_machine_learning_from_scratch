import pandas as pd
from random import uniform, normalvariate
from sklearn.linear_model import QuantileRegressor

# Learn more: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html

# Generate random data for y = 4x + 50
# Desmos graph: https://www.desmos.com/calculator/doesy3llvy

def f(x):
    return 4 * x + 50

rows = []

for i in range(1000):
    x = round(uniform(1, 20), 2)
    rows.append([x, round(f(x) + normalvariate(0, 50), 2)])

data = pd.DataFrame(columns=["x", "y"], data=rows)

# Input data
X = data.iloc[:, 0:1].values
Y = data.iloc[:, 1].values

# Fit a line with 80% of points under it
# alpha=0 turns off regularization so it matches the hill climbing example
fit = QuantileRegressor(quantile=.80, alpha=0).fit(X, Y)

m = fit.coef_[0]
b = fit.intercept_
print(m, b)

# Calculate percentage of points below line
percent_under_curve = sum(Y <= (m * X[:, 0] + b)) / len(Y)
print("Percent under line: {0}".format(percent_under_curve))
