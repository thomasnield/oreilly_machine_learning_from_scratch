import pandas as pd
from sklearn.linear_model import LogisticRegression

# Learn more: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

data = pd.read_csv("https://tinyurl.com/y2cocoo7")

# grab independent variable column
inputs = data.iloc[:, :-1].values

# grab dependent variable column
output = data.iloc[:, -1].values

# build logistic regression, note LogisticRegressionCV is also recommended to use cross-validation
# Note that scikit-learn applies a little regularization by default,
# so the coefficients will be a bit smaller than the hill climbing example
fit = LogisticRegression().fit(inputs, output)

# Print coefficients:
print("COEFFICIENTS: {0}".format(fit.coef_.flatten()))
print("INTERCEPT: {0}".format(fit.intercept_.flatten()))

# Test a prediction
print("x=1.5, y={0}".format(fit.predict([[1.5]])))
print("x=18.5, y={0}".format(fit.predict([[18.5]])))
