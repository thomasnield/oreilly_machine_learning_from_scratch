import pandas as pd
from sklearn.linear_model import LogisticRegression

# Learn more: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

employee_data = pd.read_csv("https://tinyurl.com/y6r7qjrp")

# grab independent variable columns
inputs = employee_data.iloc[:, :-1].values

# grab dependent "did_quit" variable column
output = employee_data.iloc[:, -1].values

# build logistic regression
# Note that scikit-learn applies a little regularization by default,
# so the coefficients will be a bit smaller than the from-scratch example
fit = LogisticRegression().fit(inputs, output)

# Print coefficients:
print("COEFFICIENTS: {0}".format(fit.coef_.flatten()))
print("INTERCEPT: {0}".format(fit.intercept_.flatten()))


# Interact and test with new employee data
def predict_employee_will_stay(sex, age, promotions, years_employed):
    probability_of_leaving = fit.predict_proba([[sex, age, promotions, years_employed]])[0][1]
    if probability_of_leaving >= .5:
        return "WILL LEAVE, {0}% chance of leaving\r\n".format(round(probability_of_leaving * 100.0, 2))
    else:
        return "WILL STAY, {0}% chance of leaving\r\n".format(round(probability_of_leaving * 100.0, 2))


# Test predictions
while True:
    n = input("\r\nPredict employee will stay or leave {sex},{age},{promotions},{years employed}: ")
    (sex, age, promotions, years_employed) = n.split(",")
    print(predict_employee_will_stay(int(sex), int(age), int(promotions), int(years_employed)))
