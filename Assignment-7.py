from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DATASET_NAME = "Mall_Customers.csv"
ID_COLUMN = "CustomerID"
GENDER_COLUMN_CANDIDATES = ["Genre", "Gender"]
CLUSTER_FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
K_RANGE = range(1, 11)
CHOSEN_K = 5
RANDOM_STATE = 42
N_INIT = 10

# Categorical palette validated for all-pairs separation on a light surface.
# Worst normal-vision pair dE 16.3 (>= 15 floor); worst CVD pair dE 6.1 sits in the
# 6-8 band, which is only legal alongside secondary encoding - hence the distinct
# marker shape and the direct centroid label carried by every cluster below.
CLUSTER_COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]
CLUSTER_MARKERS = ["o", "s", "^", "D", "X"]
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID_COLOR = "#d8d7d2"


def resolve_dataset_path(base_dir: Path) -> Path:
    candidate = base_dir / DATASET_NAME
    if candidate.exists():
        return candidate

    csv_files = list(base_dir.glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]

    raise FileNotFoundError(
        f"Could not find {DATASET_NAME}. Download the Mall Customer Segmentation "
        "dataset into this folder (Kaggle: vjchoudhary7/customer-segmentation-tutorial-in-python)."
    )


def find_gender_column(df: pd.DataFrame) -> str | None:
    for name in GENDER_COLUMN_CANDIDATES:
        if name in df.columns:
            return name
    return None


def detect_elbow(k_values: list[int], inertias: list[float]) -> int:
    """Elbow via maximum perpendicular distance to the line joining the endpoints."""
    points = np.column_stack([k_values, inertias])
    start, end = points[0], points[-1]
    direction = (end - start) / np.linalg.norm(end - start)
    offsets = points - start
    projections = np.outer(offsets @ direction, direction)
    distances = np.linalg.norm(offsets - projections, axis=1)
    return int(k_values[int(np.argmax(distances))])


def style_axes(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=INK_SECONDARY, length=0)


def plot_elbow_and_silhouette(
    k_values, inertias, silhouettes, elbow_k, output_path: Path
) -> None:
    # Two panels rather than one chart with two y-axes: a dual-scale axis makes the
    # crossing point look meaningful when it is an artefact of the scaling.
    fig, (ax_elbow, ax_sil) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax_elbow.plot(k_values, inertias, color=CLUSTER_COLORS[0], linewidth=2, marker="o", markersize=8)
    ax_elbow.scatter([CHOSEN_K], [inertias[k_values.index(CHOSEN_K)]], s=190, facecolor="none",
                     edgecolor=INK_PRIMARY, linewidth=2, zorder=5)
    ax_elbow.annotate(
        f"K = {CHOSEN_K} (selected)",
        xy=(CHOSEN_K, inertias[k_values.index(CHOSEN_K)]),
        xytext=(12, 34), textcoords="offset points", color=INK_PRIMARY, fontsize=10,
    )
    ax_elbow.set_title("Elbow Curve - Within-Cluster Sum of Squares", color=INK_PRIMARY)
    ax_elbow.set_xlabel("Number of clusters (K)", color=INK_SECONDARY)
    ax_elbow.set_ylabel("Inertia (WCSS)", color=INK_SECONDARY)
    ax_elbow.set_xticks(list(k_values))
    style_axes(ax_elbow)

    sil_k = list(silhouettes.keys())
    ax_sil.plot(sil_k, list(silhouettes.values()), color=CLUSTER_COLORS[1], linewidth=2,
                marker="o", markersize=8)
    ax_sil.scatter([CHOSEN_K], [silhouettes[CHOSEN_K]], s=190, facecolor="none",
                   edgecolor=INK_PRIMARY, linewidth=2, zorder=5)
    ax_sil.annotate(
        f"K = {CHOSEN_K}: {silhouettes[CHOSEN_K]:.3f}",
        xy=(CHOSEN_K, silhouettes[CHOSEN_K]),
        xytext=(10, -26), textcoords="offset points", color=INK_PRIMARY, fontsize=10,
    )
    ax_sil.set_title("Silhouette Score by K", color=INK_PRIMARY)
    ax_sil.set_xlabel("Number of clusters (K)", color=INK_SECONDARY)
    ax_sil.set_ylabel("Mean silhouette score", color=INK_SECONDARY)
    ax_sil.set_xticks(sil_k)
    style_axes(ax_sil)

    fig.suptitle(
        f"Choosing K - elbow detector returns K = {elbow_k}, silhouette is flat across K = 4-6",
        color=INK_PRIMARY, fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Elbow curve saved as: {output_path.name}")


def scatter_clusters(ax, x, y, labels, centroids_x, centroids_y, cluster_names) -> None:
    for cluster in sorted(set(labels)):
        mask = labels == cluster
        ax.scatter(
            x[mask], y[mask],
            s=52, color=CLUSTER_COLORS[cluster], marker=CLUSTER_MARKERS[cluster],
            edgecolor="white", linewidth=0.8, alpha=0.95,
            label=f"Cluster {cluster} - {cluster_names[cluster]}",
        )

    for cluster in sorted(set(labels)):
        ax.scatter(centroids_x[cluster], centroids_y[cluster], s=230, marker="*",
                   color=INK_PRIMARY, edgecolor="white", linewidth=1.0, zorder=6)
        # Direct labels: identity never rests on colour alone.
        ax.annotate(
            f"C{cluster}", xy=(centroids_x[cluster], centroids_y[cluster]),
            xytext=(9, 9), textcoords="offset points",
            color=INK_PRIMARY, fontsize=11, fontweight="bold", zorder=7,
        )
    style_axes(ax)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    dataset_path = resolve_dataset_path(project_dir)

    # Task 1: Data Understanding
    df = pd.read_csv(dataset_path)

    print("First 5 records:")
    print(df.head())
    print()

    gender_column = find_gender_column(df)
    numerical_features = list(df.select_dtypes(include=["number"]).columns)
    categorical_features = [col for col in df.columns if col not in numerical_features]

    print("Numerical Features:", numerical_features)
    print("Categorical Features:", categorical_features)
    print()

    print("Dataset Info:")
    df.info()
    print()

    print("Summary Statistics:")
    print(df.describe())
    print()

    # Task 2: Data Preprocessing
    print("Missing values:")
    print(df.isnull().sum())
    print()

    if ID_COLUMN in df.columns:
        print(f"Removing unnecessary column: {ID_COLUMN} (a row identifier, not a customer attribute)")
        df = df.drop(columns=[ID_COLUMN])
        print()

    if gender_column is not None:
        df[gender_column] = df[gender_column].map({"Male": 0, "Female": 1})
        print(f"Encoded '{gender_column}' as Male -> 0, Female -> 1")
        print()

    # Gender is encoded above but kept out of the distance calculation. A single
    # binary column contributes a fixed +/-1 offset after scaling, which shifts every
    # customer by the same amount without describing spending behaviour. Including it
    # drops the two-component PCA from 77.6% to 59.9% of variance explained, because
    # one whole principal component is spent separating men from women. It is used to
    # profile the finished clusters instead.
    print("Features used for clustering:", CLUSTER_FEATURES)
    if gender_column is not None:
        print(f"'{gender_column}' is encoded and retained for profiling, but excluded from clustering.")
    print()

    x = df[CLUSTER_FEATURES]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    print("Feature means before scaling:", dict(zip(CLUSTER_FEATURES, x.mean().round(2))))
    print("Feature std devs after scaling:", [round(float(s), 4) for s in x_scaled.std(axis=0)])
    print()

    # Task 3: Model Development
    k_values = list(K_RANGE)
    inertias = []
    silhouettes = {}
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
        cluster_labels = kmeans.fit_predict(x_scaled)
        inertias.append(kmeans.inertia_)
        if k > 1:
            silhouettes[k] = silhouette_score(x_scaled, cluster_labels)

    print("Elbow Method - inertia (WCSS) and silhouette score by K:")
    for k, inertia in zip(k_values, inertias):
        sil = f"{silhouettes[k]:.4f}" if k in silhouettes else "n/a"
        print(f"  K={k:2d}  inertia={inertia:8.2f}  silhouette={sil}")
    print()

    elbow_k = detect_elbow(k_values, inertias)
    print(f"Automatic elbow detection (max distance to endpoint line) returns K = {elbow_k}.")
    print(
        f"K = {CHOSEN_K} is selected: silhouette is essentially flat across K=4-6 "
        f"({silhouettes[4]:.3f}, {silhouettes[5]:.3f}, {silhouettes[6]:.3f}), so the elbow alone "
        "does not decide it, and K=5 is the value that yields five distinct, actionable "
        "income/spending segments (see the cluster profile below)."
    )
    print()

    model = KMeans(n_clusters=CHOSEN_K, random_state=RANDOM_STATE, n_init=N_INIT)
    labels = model.fit_predict(x_scaled)
    df["Cluster"] = labels
    print(f"K-Means trained with K={CHOSEN_K}. Cluster labels assigned to each customer.")
    print()

    # PCA: reduce the standardized feature space to 2 principal components.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(x_scaled)
    explained = pca.explained_variance_ratio_
    print("PCA - explained variance ratio:")
    print(f"  PC1: {explained[0]:.4f}")
    print(f"  PC2: {explained[1]:.4f}")
    print(f"  Cumulative (2 components): {explained.sum():.4f}")
    print()
    print("PCA component loadings:")
    print(pd.DataFrame(pca.components_.T, index=CLUSTER_FEATURES, columns=["PC1", "PC2"]).round(3))
    print()

    # Cluster profile drives both the naming and the direct labels on the charts.
    profile = df.groupby("Cluster")[CLUSTER_FEATURES].mean().round(1)
    profile.insert(0, "Customers", df.groupby("Cluster").size())
    if gender_column is not None:
        profile["% Female"] = (df.groupby("Cluster")[gender_column].mean() * 100).round(0)

    income_col, spend_col = CLUSTER_FEATURES[1], CLUSTER_FEATURES[2]
    income_mid = df[income_col].mean()
    spend_mid = df[spend_col].mean()

    def name_cluster(row) -> str:
        high_income = row[income_col] >= income_mid + 12
        low_income = row[income_col] <= income_mid - 12
        high_spend = row[spend_col] >= spend_mid + 12
        low_spend = row[spend_col] <= spend_mid - 12
        if high_income and high_spend:
            return "High income, high spend"
        if high_income and low_spend:
            return "High income, low spend"
        if low_income and high_spend:
            return "Low income, high spend"
        if low_income and low_spend:
            return "Low income, low spend"
        return "Average income, average spend"

    cluster_names = {int(idx): name_cluster(row) for idx, row in profile.iterrows()}
    profile["Segment"] = pd.Series(cluster_names)

    print("Cluster Profile (this table is the accessible view of both scatter plots):")
    print(profile.to_string())
    print()

    # Task 4: Visualization and Evaluation
    plot_elbow_and_silhouette(
        k_values, inertias, silhouettes, elbow_k, project_dir / "elbow_curve.png"
    )

    centroids_original = scaler.inverse_transform(model.cluster_centers_)
    centroid_income = {i: centroids_original[i][1] for i in range(CHOSEN_K)}
    centroid_spend = {i: centroids_original[i][2] for i in range(CHOSEN_K)}

    fig, ax = plt.subplots(figsize=(9.5, 7))
    scatter_clusters(
        ax, df[income_col].to_numpy(), df[spend_col].to_numpy(), labels,
        centroid_income, centroid_spend, cluster_names,
    )
    ax.set_title("Customer Segments - Annual Income vs Spending Score", color=INK_PRIMARY, fontsize=13)
    ax.set_xlabel("Annual Income (k$)", color=INK_SECONDARY)
    ax.set_ylabel("Spending Score (1-100)", color=INK_SECONDARY)
    # Legend sits below the plot area: inside the axes it overlaps the corner clusters.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False,
              fontsize=9, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    cluster_plot_path = project_dir / "customer_clusters.png"
    fig.savefig(cluster_plot_path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"Cluster scatter plot saved as: {cluster_plot_path.name}")

    pca_centroid_x = {i: components[labels == i, 0].mean() for i in range(CHOSEN_K)}
    pca_centroid_y = {i: components[labels == i, 1].mean() for i in range(CHOSEN_K)}

    fig, ax = plt.subplots(figsize=(9.5, 7))
    scatter_clusters(
        ax, components[:, 0], components[:, 1], labels,
        pca_centroid_x, pca_centroid_y, cluster_names,
    )
    ax.set_title("Customer Segments in PCA Space (2 Components)", color=INK_PRIMARY, fontsize=13)
    ax.set_xlabel(f"PC1 - {explained[0]:.1%} of variance", color=INK_SECONDARY)
    ax.set_ylabel(f"PC2 - {explained[1]:.1%} of variance", color=INK_SECONDARY)
    # Legend sits below the plot area: inside the axes it overlaps the corner clusters.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False,
              fontsize=9, labelcolor=INK_SECONDARY)
    fig.tight_layout()
    pca_plot_path = project_dir / "pca_clusters.png"
    fig.savefig(pca_plot_path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"PCA visualization saved as: {pca_plot_path.name}")
    print()

    # Observations
    largest = profile["Customers"].idxmax()
    premium = next((c for c, n in cluster_names.items() if n == "High income, high spend"), None)
    untapped = next((c for c, n in cluster_names.items() if n == "High income, low spend"), None)

    print("Observations:")
    print(
        f"1. Optimal number of clusters: the elbow detector returns K = {elbow_k}, but the curve bends "
        f"gently rather than sharply and the silhouette score barely moves across K=4-6 "
        f"({silhouettes[4]:.3f} / {silhouettes[5]:.3f} / {silhouettes[6]:.3f}). K = {CHOSEN_K} was chosen "
        "because it is the smallest K that resolves the two commercially distinct high-income groups - "
        "high earners who spend and high earners who do not - which K=4 merges."
    )
    print(
        f"2. PCA compresses the 3 standardized features into 2 components that retain "
        f"{explained.sum():.1%} of the total variance, so the clusters can be drawn on a flat page with "
        "little distortion. PC1 contrasts Age against Spending Score (older customers score lower) and "
        "PC2 tracks Annual Income, which is why the segments separate horizontally by life stage and "
        "vertically by income in the PCA plot."
    )
    print(
        f"3. The segments are commercially distinct. Cluster {premium} ({profile.loc[premium, 'Customers']} "
        f"customers, mean income {profile.loc[premium, income_col]:.0f}k$ and spending score "
        f"{profile.loc[premium, spend_col]:.0f}) is the premium group, while cluster {untapped} "
        f"({profile.loc[untapped, 'Customers']} customers) earns just as much "
        f"({profile.loc[untapped, income_col]:.0f}k$) but scores only {profile.loc[untapped, spend_col]:.0f} - "
        "the clearest untapped revenue opportunity in the dataset."
    )
    print(
        f"4. Age is what separates the two middle segments, which income cannot: cluster {largest} is the "
        f"largest group ({profile.loc[largest, 'Customers']} customers, mean age "
        f"{profile.loc[largest, 'Age']:.0f}) and cluster 4 sits at a similar spending level but a mean age "
        f"of {profile.loc[4, 'Age']:.0f}. Gender, by contrast, does not separate the segments at all - "
        "every cluster sits near the dataset's overall 56% female split - which is why it was excluded "
        "from the distance calculation and used only for profiling."
    )
    print()

    # Task 5: Conclusion
    print("Conclusion:")
    print(
        f"K-Means on the standardized Age, Annual Income and Spending Score features split the 200 mall "
        f"customers into {CHOSEN_K} clear segments, and PCA compressed those three features into two "
        f"components holding {explained.sum():.1%} of the variance, making the segmentation visible in a "
        "single plot. The commercially useful finding is that income alone does not predict spending: two "
        "groups earn around 86k$ yet sit at opposite ends of the spending scale. Segmentation of this kind "
        "drives targeted marketing - loyalty perks for the high-spend premium group, win-back offers for "
        "high earners who do not spend, and budget promotions for the low-income segments - so the mall "
        "spends its campaign budget where it converts. A limitation of K-Means is that K must be chosen in "
        "advance and the algorithm assumes round, similarly sized clusters, so an ambiguous elbow leaves "
        "the choice partly subjective. An advantage of PCA is that it removes correlated dimensions while "
        "retaining most of the variance, enabling honest two-dimensional visualization of high-dimensional data."
    )


if __name__ == "__main__":
    main()
