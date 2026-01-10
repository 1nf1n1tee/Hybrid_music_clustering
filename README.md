Here is the revised, professional `README.md` suitable for your academic project submission.

```markdown
# Unsupervised VAE for Hybrid Music Clustering

## Project Overview
This project implements an unsupervised learning pipeline using Variational Autoencoders (VAEs) to cluster hybrid language music tracks (MIR-1K Dataset). The goal is to extract latent representations from multi-modal data (Audio MFCCs + Lyrics TF-IDF) and perform clustering to identify singer identities or musical styles.

This repository covers three levels of complexity:
- **Easy:** Baseline PCA vs. Linear VAE.
- **Medium:** Convolutional VAE (1D-CNN) with Hybrid Features (Audio+Text).
- **Hard:** Conditional VAE (CVAE) with Supervised Metrics (Purity, NMI).

## Project Structure
Neural networks project/
├── data/
│   ├── audio/          # WAV files (MIR-1K)
│   └── lyrics/         # TXT files (Lyrics)
├── src/
│   ├── dataset.py      # Hybrid data loading & label extraction
│   ├── vae.py          # VAE, Conv1DVAE, and CVAE architectures
│   ├── clustering.py   # Baseline PCA+KMeans logic
│   └── evaluation.py   # Metrics: Silhouette, ARI, Purity, NMI
├── notebooks/
│   └── exploratory.ipynb  # Main execution notebook (All tasks)
├── results/
│   ├── results_easy.csv    # Baseline comparison
│   ├── results_medium.csv  # ConvVAE + Hybrid results
│   ├── results_hard.csv    # CVAE + Supervised metrics
│   └── pca_kmeans_baseline.png
├── requirements.txt
└── README.md

## Installation and Usage

1. **Install Dependencies**
   Run the following command to install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
   (Requires: torch, numpy, pandas, scikit-learn, librosa, matplotlib)

2. **Run the Notebook**
   Open `notebooks/exploratory.ipynb` and run all cells sequentially. The notebook handles data loading, model training, and evaluation for all three tasks.

## Method and Experiments

### 1. Easy Task: Baseline vs. Linear VAE
- **Goal:** Compare standard dimensionality reduction (PCA) with a basic Linear VAE.
- **Method:** 
    - Input: MFCC Audio Features (40 dims).
    - Clustering: K-Means (k=3).
- **Result:** PCA naturally achieves higher silhouette scores due to variance maximization, while VAE regularizes the space into a continuous Gaussian, resulting in overlapping but generative clusters.

### 2. Medium Task: Convolutional Hybrid VAE
- **Goal:** Improve representation using a 1D-Convolutional Encoder and Multi-modal features.
- **Architecture:** `Conv1DVAE` with 1D Convolutional layers to capture temporal audio patterns.
- **Features:** Hybrid Vector (90 dims) = Audio MFCC (40) + Lyrics TF-IDF (50).
- **Evaluation:** Compared KMeans, Agglomerative, and DBSCAN.
- **Key Finding:** Agglomerative Clustering yielded the best Davies-Bouldin Index (1.20), indicating more compact clusters than KMeans.

### 3. Hard Task: Conditional VAE (CVAE)
- **Goal:** Disentangle singer identity using supervision.
- **Architecture:** `CVAE` (Conditional VAE) taking Class Labels (Singer ID) as input alongside features.
- **Metrics:** Cluster Purity, Normalized Mutual Information (NMI), Adjusted Rand Index (ARI).
- **Result:** CVAE achieved a Cluster Purity of approximately 17.3% (vs random chance ~5%), demonstrating the model's ability to learn singer-specific structures better than the unsupervised baseline.

## Results Summary

| Task | Method | Silhouette | Davies-Bouldin | Purity |
| :--- | :--- | :--- | :--- | :--- |
| **Easy** | PCA + KMeans | 0.237 | N/A | N/A |
| **Easy** | Linear VAE | 0.161 | N/A | N/A |
| **Medium** | ConvVAE + Agglomerative | 0.119 | 1.20 | 0.015 |
| **Hard** | CVAE + KMeans | 0.102 | 1.45 | 0.173 |

## Acknowledgments
- Dataset: MIR-1K (Multimedia Information Retrieval Lab)
- Course: Neural Networks (Jan 2026)
```