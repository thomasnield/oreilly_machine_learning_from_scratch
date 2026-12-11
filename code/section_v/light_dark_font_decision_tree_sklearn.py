import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

# Build a decision tree using SciKit-Learn

# Learn more:
# https://scikit-learn.org/stable/modules/tree.html

training_data = pd.read_csv("https://tinyurl.com/y2qmhfsr")

# grab red, green, and blue columns
inputs = training_data.iloc[:, 0:3]

# grab dependent "dark font" variable column
output = training_data.iloc[:, -1]

# build decision tree using gini impurity
fit = DecisionTreeClassifier(criterion="gini").fit(inputs.values, output.values)

# Print the tree
print(export_text(fit, feature_names=list(inputs.columns)))

# Predict font for a black background, 1 means dark font and 0 means light font
print(fit.predict([[0, 0, 0]]))
