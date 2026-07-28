# Customer Segmentation using K-Means Clustering and PCA (Assignment-7)

## Objective
Segment mall customers into distinct groups based on their income and spending behaviour using **K-Means clustering**, and apply **Principal Component Analysis (PCA)** to visualize those clusters in two dimensions for targeted marketing.

## Dataset Link
- Kaggle: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

> The dataset is **not** committed to this repository. Download `Mall_Customers.csv` from the Kaggle link above and place it in this folder before running the script.

200 customers, 5 columns: `CustomerID`, `Genre`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`.

## Libraries Used
- pandas
- scikit-learn
- matplotlib
- numpy

## Methodology
1. Load the dataset with Pandas and display the first five records.
2. Identify numerical features (`CustomerID`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`) and the categorical feature (`Genre`).
3. Display dataset info and summary statistics.
4. Check for missing values — none present.
5. Remove `CustomerID` (a row identifier, not a customer attribute).
6. Encode `Genre` (Male → 0, Female → 1).
7. Standardize the clustering features with `StandardScaler`.
8. Run K-Means for K = 1…10, recording inertia (WCSS) and silhouette score.
9. Determine the elbow programmatically (maximum perpendicular distance from each point to the line joining the endpoints of the inertia curve), and select K.
10. Train the final K-Means model and assign a cluster label to every customer.
11. Apply PCA to reduce the standardized features to 2 principal components.
12. Plot the elbow curve, the income-vs-spending cluster scatter, and the PCA scatter; profile each cluster.

### Why `Genre` is encoded but excluded from clustering
Task 2 asks for categorical variables to be encoded "if required", and `Genre` is encoded as specified. It is deliberately kept **out of the distance calculation**, for measured reasons:

| Feature set used for clustering | 2-component PCA variance retained | Silhouette at best K |
|---|---|---|
| Age + Income + Spending | **77.6 %** | 0.428 |
| Genre + Age + Income + Spending | 59.9 % | no peak — rises monotonically to K=10 |

A single binary column contributes a fixed ±1 offset after scaling, which shifts every customer by the same amount without describing spending behaviour. Adding it spends an entire principal component on separating men from women, collapsing the 2-D PCA view from 77.6 % to 59.9 % of variance and destroying the silhouette peak. `Genre` is therefore used to **profile** the finished clusters instead — where it turns out every segment sits near the dataset's overall 56 % female split, i.e. gender does not distinguish these customer groups at all.

## Results

### Choosing K
| K | Inertia (WCSS) | Silhouette |
|---|---|---|
| 2 | 389.39 | 0.3355 |
| 3 | 295.21 | 0.3578 |
| 4 | 205.23 | 0.4040 |
| **5** | **168.25** | **0.4166** |
| 6 | 133.87 | 0.4284 |
| 7 | 117.01 | 0.4172 |

The automatic elbow detector returns **K = 4**, but the curve bends gently rather than sharply and the silhouette score is essentially flat across K = 4–6 (0.404 / 0.417 / 0.428). **K = 5 was selected**: it is the smallest K that resolves the two commercially distinct high-income groups — high earners who spend and high earners who do not — which K = 4 merges into one. This is a judgement call the elbow alone does not settle, and it is reported as such rather than presented as a clean mathematical result.

### PCA
| Component | Variance explained |
|---|---|
| PC1 | 44.3 % |
| PC2 | 33.3 % |
| **Cumulative** | **77.6 %** |

Loadings:

| Feature | PC1 | PC2 |
|---|---|---|
| Age | 0.706 | 0.030 |
| Annual Income (k$) | -0.048 | 0.999 |
| Spending Score (1-100) | -0.706 | -0.038 |

PC1 contrasts Age against Spending Score (older customers score lower); PC2 is essentially Annual Income.

### Cluster Profile
This table is also the accessible (non-colour) view of both scatter plots.

| Cluster | Customers | Mean Age | Mean Income (k$) | Mean Spending Score | % Female | Segment |
|---|---|---|---|---|---|---|
| 0 | 20 | 46.2 | 26.8 | 18.4 | 60 % | Low income, low spend |
| 1 | 54 | 25.2 | 41.1 | 62.2 | 59 % | Low income, high spend |
| 2 | 40 | 32.9 | 86.1 | 81.5 | 55 % | High income, high spend |
| 3 | 39 | 39.9 | 86.1 | 19.4 | 49 % | High income, low spend |
| 4 | 47 | 55.6 | 54.4 | 48.9 | 57 % | Average income, average spend |

### Plots
- `elbow_curve.png` — elbow curve and silhouette score, as two panels (a single chart with two y-axes would make the crossing point look meaningful when it is an artefact of the scaling)
- `customer_clusters.png` — Annual Income vs Spending Score, coloured by cluster, with centroids
- `pca_clusters.png` — the same clusters plotted on PC1/PC2

Each cluster carries a distinct colour **and** a distinct marker shape **and** a direct centroid label, so the segments remain distinguishable in greyscale and for colour-vision-deficient readers. The palette was validated for all-pairs separation on a light surface (worst normal-vision pair ΔE 16.3, above the 15 floor; worst CVD pair ΔE 6.1, which is only acceptable alongside the secondary encoding described).

## Observations
1. **Optimal number of clusters.** The elbow detector returns K = 4 and the silhouette peaks weakly at K = 6, so the data does not hand over a single unambiguous answer. K = 5 was chosen because it is the smallest K that separates the two high-income groups with opposite spending behaviour — a distinction worth real money to the mall — while keeping the silhouette (0.417) statistically indistinguishable from the best value observed.
2. **How PCA helps.** PCA compresses the three standardized features into two components retaining 77.6 % of the total variance, so the segmentation can be drawn on a flat page with little distortion. It also makes the structure interpretable: because PC1 contrasts Age with Spending Score and PC2 tracks Income, the segments separate horizontally by life stage and vertically by income. Without PCA, showing a 3-D feature space would require either a rotating 3-D plot or three separate pairwise scatter plots.
3. **The segments are commercially distinct.** Cluster 2 (40 customers, income 86k$, spending score 82) is the premium group. Cluster 3 (39 customers) earns exactly as much (86k$) but scores only 19 — the clearest untapped revenue opportunity in the dataset, and proof that income alone does not predict spending.
4. **Age separates what income cannot.** Cluster 1 is the largest segment (54 customers, mean age 25, spending score 62) while cluster 4 (mean age 56) sits at a similar income band but spends noticeably less. Gender, by contrast, does not separate the segments at all — every cluster sits near the overall 56 % female split.

## Conclusion (100–150 words)
K-Means on standardized Age, Income and Spending Score split the 200 mall customers into five clear segments, and PCA compressed those features into two components holding 77.6 % of the variance, making the segmentation visible in one plot. The commercially useful finding is that income alone does not predict spending: two groups earn around 86k$ yet sit at opposite ends of the spending scale. Segmentation like this drives targeted marketing — loyalty perks for the premium group, win-back offers for high earners who do not spend, budget promotions for low-income segments — so budget goes where it converts. A K-Means limitation is that K must be fixed in advance and the algorithm assumes round, similarly sized clusters, so an ambiguous elbow leaves the choice partly subjective. An advantage of PCA is that it retains most of the variance in fewer dimensions, enabling honest two-dimensional visualization of high-dimensional data.

## How to Run
1. Download `Mall_Customers.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) and place it in this folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run:
   ```bash
   python Assignment-7.py
   ```

The script writes `elbow_curve.png`, `customer_clusters.png` and `pca_clusters.png`.

## Files
- `Assignment-7.py` — full solution (Tasks 1–5)
- `elbow_curve.png`, `customer_clusters.png`, `pca_clusters.png` — generated plots
- `requirements.txt` — dependencies
- `README.md` — this file

## Submission Checklist
- `Assignment-7.py`
- `README.md` with Objective, Dataset Link, Libraries Used, Methodology, Results, Conclusion
- Dataset not redistributed — Kaggle link provided instead
- Public GitHub repository link submitted in the Google Form
