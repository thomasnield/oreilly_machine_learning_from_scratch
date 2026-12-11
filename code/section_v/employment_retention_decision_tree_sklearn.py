import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

# Build a decision tree using SciKit-Learn

# Learn more:
# https://scikit-learn.org/stable/modules/tree.html

employee_data = pd.read_csv("https://tinyurl.com/y6r7qjrp")

# grab independent variable columns
inputs = employee_data.iloc[:, :-1]

# grab dependent "did_quit" variable column
output = employee_data.iloc[:, -1]

# build decision tree using gini impurity
fit = DecisionTreeClassifier(criterion="gini").fit(inputs.values, output.values)

# Print the tree
print(export_text(fit, feature_names=list(inputs.columns)))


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
