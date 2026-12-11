import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Use the elbow method to choose the number of clusters (k)

# Learn more:
# https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html

# Declare point array
points = pd.read_csv("https://tinyurl.com/y25lvxug")

# Run k-means for k = 1 through 10 and record the inertia of each,
# which is the sum of squared distances from every point to its nearest centroid
ks = range(1, 11)
inertias = []

for k in ks:
    # n_init=10 runs k-means 10 times with different starting centroids and keeps the best,
    # so an unlucky start doesn't put a bump in the curve
    kmeans = KMeans(n_clusters=k, n_init=10).fit(points)
    inertias.append(kmeans.inertia_)
    print(k, kmeans.inertia_)

# Plot inertia against k and look for the "elbow,"
# where adding another centroid stops buying much improvement
plt.plot(ks, inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()
