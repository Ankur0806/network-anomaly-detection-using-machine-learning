import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def visualize_data(X):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plt.figure(figsize=(8,6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], s=5)
    plt.title("Network Traffic Visualization (PCA)")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.show()
