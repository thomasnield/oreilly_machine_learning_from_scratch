import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Learn more: https://scikit-learn.org/stable/modules/neural_networks_supervised.html

all_data = pd.read_csv("https://tinyurl.com/y2qmhfsr")

# Extract the input columns, scale down by 255
all_inputs = (all_data.iloc[:, 0:3].values / 255.0)
all_outputs = all_data.iloc[:, -1].values

# Split train and test data sets
X_train, X_test, Y_train, Y_test = train_test_split(all_inputs, all_outputs,
    test_size=1 / 3)

# Build neural network with one hidden layer of 3 nodes using ReLU,
# and a logistic output node, just like the from-scratch version
# max_iter gives it enough training passes to settle on a solution
nn = MLPClassifier(hidden_layer_sizes=(3,), activation="relu", max_iter=2000)

# Train the network with backpropagation
nn.fit(X_train, Y_train)

# Calculate accuracy
print("ACCURACY: ", nn.score(X_test, Y_test))
