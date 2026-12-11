import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Learn more: https://scikit-learn.org/stable/modules/naive_bayes.html#multinomial-naive-bayes

bank_transactions = pd.read_csv("https://tinyurl.com/yy38e9jj")

# grab the memo and category columns
memos = bank_transactions.iloc[:, 2]
categories = bank_transactions.iloc[:, 3]

# Turn each memo into a row of 1s and 0s, marking which words it contains
vectorizer = CountVectorizer(binary=True)
inputs = vectorizer.fit_transform(memos)

# Naive Bayes compares all the categories at once
# alpha=.1 adds a little to each word count to prevent 0 probabilities, like the from-scratch version
# fit_prior=False ignores how common each category is, which also matches the from-scratch version
fit = MultinomialNB(alpha=.1, fit_prior=False).fit(inputs, categories)

while True:
    memo = input("Input a bank memo to predict its category:")
    probabilities = fit.predict_proba(vectorizer.transform([memo]))[0]

    best_index = probabilities.argmax()
    best_category = fit.classes_[best_index]
    best_probability = probabilities[best_index]

    print("{0}, Probability: {1}%\r\n".format(best_category, round(best_probability * 100.0, 6)))
