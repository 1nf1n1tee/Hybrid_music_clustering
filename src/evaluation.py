# src/evaluation.py
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

def evaluate_clustering(X, labels):
    # Handle noise in DBSCAN (label -1)
    if len(set(labels)) < 2:
        return {"error": "Less than 2 clusters found"}
        
    return {
        "silhouette": silhouette_score(X, labels),
        "calinski": calinski_harabasz_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels) # Lower is better
    }
