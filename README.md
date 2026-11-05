# Customer segmentation with unsupervised learning

Grouping 200 customers into segments by age, income and spending, comparing five clustering algorithms, and checking that the result holds up. K-Means finds **six stable segments** (silhouette score 0.43), and two other algorithms built on different ideas find almost the same ones.

![Customer segments found by K-Means](figures/segments.png)

## Why this matters

The data comes from a shopping mall, but the question is one that banks, card issuers and buy-now-pay-later providers ask every day: **who earns what, who spends what, and where do those two disagree?** A young customer who spends heavily on a low income needs different products, and carries different risk, from a high earner who barely spends. Segmentation is how a business finds those groups without labels.

This started as polytechnic coursework. I later went back to it to fix problems in the original version and to add a proper model comparison, stability checks and segment profiles.

## Method

1. **Explore the data.** Income and spending are uncorrelated overall (0.01), but the scatter plot shows five clear groups. Age has a moderate negative link with spending: nobody over 40 has a spending score above 60.
2. **Prepare features.** Cluster on age, income and spending, standardised so no feature dominates. Gender is left out on purpose: men and women look almost identical on the other features, and building financial segments on gender raises fairness problems. It is used afterwards only to describe each segment.
3. **Compare five algorithms**, each tuned in its own way: K-Means (silhouette over *k*), hierarchical clustering (Ward dendrogram), DBSCAN (k-distance plot and grid search, capped at 10% noise), Affinity Propagation (preference search) and a Gaussian Mixture Model (BIC).
4. **Check stability** across random seeds and random 80% samples of the customers.
5. **Profile the segments** and interpret them for financial services.

## Results

| Model | Clusters | Silhouette (higher is better) | Davies-Bouldin (lower is better) |
|---|---|---|---|
| **K-Means** | 6 | **0.428** | **0.825** |
| Affinity Propagation | 6 | 0.425 | 0.834 |
| Hierarchical (Ward) | 6 | 0.420 | 0.852 |
| Gaussian Mixture | 5 | 0.343 | 1.141 |
| DBSCAN | 3 (+15 noise) | 0.215 | 0.950 |

The top three are close on score, and more importantly they **agree on the segments themselves**. K-Means and Affinity Propagation match at 0.98 adjusted Rand index, and K-Means and hierarchical clustering at 0.89.

![Agreement between models](figures/model_agreement.png)

**Stability:** across 20 random seeds, every K-Means run agrees with the first at 0.95 ARI or higher. Refitting on 50 random 80% samples of the customers gives a mean ARI of 0.96 with the full model.

## The six segments

| # | Segment | Customers | Avg age | Avg income (k$) | Avg spending (1-100) | What a bank or fintech might do |
|---|---|---|---|---|---|---|
| 1 | Young, low income, high spend | 23 | 25 | 25 | 78 | Most likely to use buy-now-pay-later or revolving credit. Affordability checks and budgeting tools. |
| 2 | Low income, low spend | 21 | 46 | 26 | 19 | Low-fee everyday accounts and savings nudges |
| 3 | Older, mid income | 45 | 56 | 54 | 49 | Retirement planning and lower-risk savings |
| 4 | Young, mid income | 39 | 27 | 57 | 48 | First credit card, starter investing, home deposit saving |
| 5 | High income, high spend | 39 | 33 | 87 | 82 | Premium rewards cards. Most profitable, worth retaining. |
| 6 | High income, low spend | 33 | 42 | 89 | 17 | Clearest wealth-management opportunity |

### What I found

- **The four "corners" of income vs spending are the obvious segments**, but the middle block only splits into two once age is included: younger (27) and older (56) customers with almost the same income and spending, who need very different products.
- **The choice of algorithm mattered less than the features and scaling.** Three different algorithms gave nearly the same answer. DBSCAN failed because the data does not have dense regions separated by gaps.
- **Fixing the random seed and numbering segments by income** was a real fix. In the original version, cluster colours changed on every run, so the written descriptions did not always match the charts.

## Limitations

- 200 customers and three features is enough to show the method, not to run a real segmentation. Real work would use transaction history, balances and product holdings.
- The spending score is assigned by the mall and its exact definition is unknown. The fintech interpretations above are illustrations, not findings about credit risk.
- Silhouette scores around 0.43 mean the segments are reasonably but not sharply separated. Customers near a boundary could reasonably belong to either side.

## Running it

```bash
git clone https://github.com/isoh375/customer-segmentation.git
cd customer-segmentation
python -m venv venv
venv\Scripts\activate        # on macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/customer_segmentation.ipynb
```

The notebook runs in under a minute on a laptop and writes its figures to `figures/`.

## Repository layout

```
├── data/customers.csv                   # 200 customers (see data/README.md)
├── notebooks/customer_segmentation.ipynb
├── figures/                             # charts used in this README
└── requirements.txt
```
