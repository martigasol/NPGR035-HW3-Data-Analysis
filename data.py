
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif, mutual_info_classif

# Load data
mat = scipy.io.loadmat("segmentation_data.mat")

X = mat["segmentation_features"]
y = mat["segmentation_labels_num"].ravel() - 1

feature_names = [
    str(np.asarray(name).squeeze())
    for name in mat["feature_names"].ravel()
]

class_names = [
    "BRICKFACE", "CEMENT", "FOLIAGE", "GRASS",
    "PATH", "SKY", "WINDOW"
]

Path("results").mkdir(exist_ok=True)

# --------------------------------------------------
# 1. General information
# --------------------------------------------------

print("DATASET INFORMATION")
print("-------------------")
print("Number of observations:", X.shape[0])
print("Number of features:", X.shape[1])
print("Number of classes:", len(np.unique(y)))
print("Missing values:", np.isnan(X).sum())

print("\nCLASS DISTRIBUTION")
for i, name in enumerate(class_names):
    print(name, ":", np.sum(y == i))

# --------------------------------------------------
# 2. Feature statistics
# --------------------------------------------------

print("\nFEATURE STATISTICS")
for i, name in enumerate(feature_names):
    print(
        f"{name:25s} "
        f"Mean: {np.mean(X[:, i]):9.3f} "
        f"Std: {np.std(X[:, i]):9.3f} "
        f"Min: {np.min(X[:, i]):9.3f} "
        f"Max: {np.max(X[:, i]):9.3f}"
    )

# Find constant features
constant_features = [
    feature_names[i]
    for i in range(X.shape[1])
    if np.std(X[:, i]) == 0
]

print("\nCONSTANT FEATURES:", constant_features)

# --------------------------------------------------
# 3. Feature distributions
# --------------------------------------------------

fig, axes = plt.subplots(4, 5, figsize=(18, 12))
axes = axes.flatten()

for i, name in enumerate(feature_names):
    axes[i].hist(X[:, i], bins=25)
    axes[i].set_title(name, fontsize=9)
    axes[i].set_ylabel("Frequency")

for i in range(len(feature_names), len(axes)):
    axes[i].axis("off")

plt.tight_layout()
plt.savefig("results/feature_distributions.png", dpi=200)
plt.show()


# --------------------------------------------------
# 4. Correlation matrix
# --------------------------------------------------

# Exclude constant features from correlation analysis
non_constant_indices = [
    i for i in range(X.shape[1])
    if np.std(X[:, i]) > 0
]

X_corr = X[:, non_constant_indices]
correlation_names = [
    feature_names[i] for i in non_constant_indices
]

correlation = np.corrcoef(X_corr, rowvar=False)

plt.figure(figsize=(14, 11))
sns.heatmap(
    correlation,
    xticklabels=correlation_names,
    yticklabels=correlation_names,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)
plt.title("Feature Correlation Matrix")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("results/correlation_matrix.png", dpi=200)
plt.show()

# Print highly correlated pairs
print("\nHIGHLY CORRELATED FEATURES")

for i in range(len(correlation_names)):
    for j in range(i + 1, len(correlation_names)):
        corr = correlation[i, j]
        if abs(corr) >= 0.95:
            print(
                correlation_names[i],
                "-",
                correlation_names[j],
                ":",
                round(corr, 4)
            )


# --------------------------------------------------
# 5. PCA analysis
# --------------------------------------------------

# Remove constant features
non_constant_indices = np.std(X, axis=0) > 0
X_reduced = X[:, non_constant_indices]

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_reduced)

# Apply PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Explained variance
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("\nPCA ANALYSIS")
print("-------------------")

for i, variance in enumerate(cumulative_variance):
    print(
        f"{i + 1} components: "
        f"{variance * 100:.2f}% explained variance"
    )

# Number of components needed for different thresholds
for threshold in [0.90, 0.95, 0.99]:
    n_components = np.argmax(cumulative_variance >= threshold) + 1
    print(
        f"Components needed for {threshold * 100:.0f}% variance:",
        n_components
    )

# Plot explained variance
plt.figure(figsize=(10, 5))

plt.bar(
    range(1, len(explained_variance) + 1),
    explained_variance,
    alpha=0.7,
    label="Individual explained variance"
)

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o",
    label="Cumulative explained variance"
)

plt.axhline(y=0.95, linestyle="--", label="95% threshold")

plt.xlabel("Number of principal components")
plt.ylabel("Explained variance")
plt.title("PCA - Explained Variance")
plt.xticks(range(1, len(explained_variance) + 1))
plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig("results/pca_variance.png", dpi=200)
plt.show()



# --------------------------------------------------
# 6. Supervised feature selection analysis
# --------------------------------------------------

# Remove constant features
non_constant_indices = np.std(X, axis=0) > 0

X_selection = X[:, non_constant_indices]
selection_names = [
    feature_names[i]
    for i in range(len(feature_names))
    if non_constant_indices[i]
]

# ANOVA F-test
f_scores, p_values = f_classif(X_selection, y)

# Mutual Information
mi_scores = mutual_info_classif(
    X_selection,
    y,
    random_state=42
)

# Create rankings
f_ranking = np.argsort(f_scores)[::-1]
mi_ranking = np.argsort(mi_scores)[::-1]

print("\nFEATURE SELECTION ANALYSIS")
print("--------------------------")

print("\nANOVA F-TEST RANKING")
for i in f_ranking:
    print(
        f"{selection_names[i]:25s} "
        f"F-score: {f_scores[i]:.3f} "
        f"p-value: {p_values[i]:.6f}"
    )

print("\nMUTUAL INFORMATION RANKING")
for i in mi_ranking:
    print(
        f"{selection_names[i]:25s} "
        f"MI score: {mi_scores[i]:.4f}"
    )

# Plot both rankings
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# ANOVA ranking
axes[0].barh(
    [selection_names[i] for i in f_ranking[::-1]],
    f_scores[f_ranking[::-1]]
)
axes[0].set_title("ANOVA F-test Feature Ranking")
axes[0].set_xlabel("F-score")

# Mutual Information ranking
axes[1].barh(
    [selection_names[i] for i in mi_ranking[::-1]],
    mi_scores[mi_ranking[::-1]]
)
axes[1].set_title("Mutual Information Feature Ranking")
axes[1].set_xlabel("Mutual Information")

plt.tight_layout()
plt.savefig(
    "results/feature_selection_ranking.png",
    dpi=200
)
plt.show()
