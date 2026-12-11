import pandas as pd
from sklearn.linear_model import LogisticRegression

# Learn more: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html

training_data = pd.read_csv("https://tinyurl.com/y2qmhfsr")

# grab red, green, and blue columns, scaled down to be between 0 and 1
inputs = training_data.iloc[:, 0:3].values / 255.0

# grab dependent "dark font" variable column
output = training_data.iloc[:, -1].values

# build logistic regression
# Note that scikit-learn applies a little regularization by default,
# so the coefficients will be a bit smaller than the hill climbing example
fit = LogisticRegression().fit(inputs, output)

# Print best result
b0 = fit.intercept_[0]
b1, b2, b3 = fit.coef_[0]
print("1.0 / (1 + exp(-({0} + {1}*r + {2}*g + {3}*b))".format(b0, b1, b2, b3))


# Interact and test with new colors
def predict_font_shade(r, g, b):
    if fit.predict([[r / 255.0, g / 255.0, b / 255.0]])[0] == 1:
        return "DARK"
    else:
        return "LIGHT"


while True:
    n = input("Predict light or dark font. Input values R,G,B: ")
    (r, g, b) = n.split(",")
    print(predict_font_shade(int(r), int(g), int(b)))
