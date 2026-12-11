import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

# Build a decision tree using SciKit-Learn

# Learn more:
# https://scikit-learn.org/stable/modules/tree.html

weather_data = pd.read_csv("https://tinyurl.com/y6o42f7v")

# grab independent variable columns
inputs = weather_data.iloc[:, :-1]

# grab dependent "good weather" variable column
output = weather_data.iloc[:, -1]

# build decision tree using gini impurity
fit = DecisionTreeClassifier(criterion="gini").fit(inputs.values, output.values)

# Print the tree
print(export_text(fit, feature_names=list(inputs.columns)))


# Interact and test with new data
def predict_weather_will_be_good(rain, lightning, cloudy, temperature):
    rate_of_good_weather = fit.predict_proba([[rain, lightning, cloudy, temperature]])[0][1]
    if rate_of_good_weather >= .5:
        return "Weather is good, {0}% chance of good weather\r\n".format(round(rate_of_good_weather * 100.0, 2))
    else:
        return "Weather is bad, {0}% chance of good weather\r\n".format(round(rate_of_good_weather * 100.0, 2))


while True:
    n = input("\r\nPredict if weather is good {rain},{lightning},{cloudy},{temperature}: ")
    (rain, lightning, cloudy, temperature) = n.split(",")
    print(predict_weather_will_be_good(int(rain), int(lightning), int(cloudy), int(temperature)))
