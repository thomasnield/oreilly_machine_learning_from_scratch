import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Build a random forest using SciKit-Learn

# Learn more:
# https://scikit-learn.org/stable/modules/ensemble.html#random-forests

employee_data = pd.read_csv("https://tinyurl.com/y6r7qjrp")

# grab independent variable columns
inputs = employee_data.iloc[:, :-1]

# grab dependent "did_quit" variable column
output = employee_data.iloc[:, -1]

# build random forest of 300 decision trees
fit = RandomForestClassifier(n_estimators=300).fit(inputs.values, output.values)

# Print how much each feature contributes to the forest's decisions
for name, importance in zip(inputs.columns, fit.feature_importances_):
    print("{0}: {1}".format(name, round(importance, 3)))


# Interact and test with new employee data
def predict_employee_will_stay(sex, age, promotions, years_employed):
    probability_of_leaving = fit.predict_proba([[sex, age, promotions, years_employed]])[0][1]
    if probability_of_leaving >= .5:
        return "WILL LEAVE, {0}% chance of leaving\r\n".format(round(probability_of_leaving * 100.0, 2))
    else:
        return "WILL STAY, {0}% chance of leaving\r\n".format(round(probability_of_leaving * 100.0, 2))


while True:
    n = input("\r\nPredict employee will stay or leave {sex},{age},{promotions},{years employed}: ")
    (sex, age, promotions, years_employed) = n.split(",")
    print(predict_employee_will_stay(int(sex), int(age), int(promotions), int(years_employed)))
