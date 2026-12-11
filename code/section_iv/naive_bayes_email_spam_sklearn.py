from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB

# Learn more: https://scikit-learn.org/stable/modules/naive_bayes.html#bernoulli-naive-bayes

messages = [
    "Hey there! I thought you might find this interesting. Click here.",
    "Get viagra for a discount as much as 90%",
    "Viagra prescription for less",
    "Even better than Viagra, try this new prescription drug",
    "My name is Natasha, I want to meet you",
    "Meet the hottest singles on the #1 dating site",

    "Hey, I left my phone at home. Email me if you need anything. I'll be in a meeting for the afternoon.",
    "Please see attachment for notes on today's meeting. Interesting findings on your market research.",
    "An item on your Amazon wish list received a discount",
    "Your prescription drug order is ready",
    "Your Amazon account password has been reset",
    "Your Amazon order"
]

is_spam = [True, True, True, True, True, True,
           False, False, False, False, False, False]

# Turn each message into a row of 1s and 0s, marking which words it contains
vectorizer = CountVectorizer(binary=True)
inputs = vectorizer.fit_transform(messages)

# Here we go! Naive Bayes happens here
# Like the from-scratch version, Bernoulli Naive Bayes looks at
# which words appear and which words do not appear in a message
# alpha=.1 adds a little to each word count to prevent 0 probabilities, like the from-scratch version
fit = BernoulliNB(alpha=.1).fit(inputs, is_spam)

while True:
    message = input("Input an email message to calculate probability of spam:")
    probability_of_spam = fit.predict_proba(vectorizer.transform([message]))[0][1]
    print("Spam probability: {0}%".format(round(probability_of_spam * 100.0, 6)))
