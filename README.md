# Customer segmentation with unsupervised learning

Grouping customers into segments without labels, comparing five clustering algorithms, and checking that the result holds up. The project has two parts:

1. **Credit card holders (main analysis).** 8,949 card holders and 12 behavioural features. K-Means finds **six stable segments**, from cash-advance users to high-spend transactors. The segments were built without any repayment data, yet they differ clearly in how customers repay: transactor segments pay in full in about 30% of months, and revolver segments in 5% or fewer.
2. **Mall customers (where it started).** 200 customers by age, income and spending. K-Means finds six stable segments (silhouette 0.43), and two other algorithms find almost the same ones.

![Credit card holder segments on the first two principal components](figures/cc_segments_pca.png)

## Why this matters

Banks, card issuers and buy-now-pay-later providers segment customers to design products, set credit limits and decide who to contact. Done well, segmentation finds customers who need help early. Done badly, it targets the most indebted customers with more credit. This project does the segmentation and also asks whether the segments are real, and how they could be misused.

This started as polytechnic coursework on the mall data. I later went back to it to fix problems in the original version, add a proper model comparison and stability checks, and then applied the same method to credit card data.

## Part 1: credit card holders

Notebook: [`notebooks/credit_card_segmentation.ipynb`](notebooks/credit_card_segmentation.ipynb). Data: the public [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) (see [`data/README.md`](data/README.md)).

### Method

1. **Clean the data.** Drop the one card holder with no credit limit, cap an impossible frequency score, and add the ratios an issuer would look at: utilisation (balance ÷ limit), cash share and payments ÷ minimum payments.
2. **Prepare features.** Every money column is heavily skewed, with many zeros (52% of card holders never take a cash advance), so they are log-transformed. Cluster on 12 features describing spending and borrowing. **All repayment columns are held out** for testing later.
3. **Compare five algorithms**: K-Means, hierarchical clustering (Ward), a Gaussian Mixture Model, DBSCAN and Affinity Propagation (on a 2,000-customer sample, as it scales with the square of the number of customers).
4. **Choose k by stability**, refitting with 10 seeds and on 10 random 80% samples.
5. **Test the segments on held-out repayment behaviour**, against 200 random segmentations as a baseline.
6. **Profile the segments**, suggest what an issuer could do with each, and discuss responsible use.

### Results

| Model | Clusters | Silhouette (higher is better) | Davies-Bouldin (lower is better) | Agreement with K-Means (ARI) |
|---|---|---|---|---|
| **K-Means** | 6 | **0.27** | 1.33 | 1.00 |
| Affinity Propagation (2,000 sample) | 7 | 0.25 | **1.32** | 0.71 |
| Gaussian Mixture | 6 | 0.21 | 2.19 | 0.52 |
| Hierarchical (Ward) | 6 | 0.20 | 1.52 | 0.54 |
| DBSCAN | no setting gave 2+ clusters with at most 10% noise | | | |

**Silhouette scores are low and nearly flat** (0.25 to 0.27 for every k from 2 to 8). Card holder behaviour is a continuum, not a set of separate groups, so I chose k by stability instead. Six is the largest k where every refit agrees with the final model at an ARI of 0.95 or more. At 7 and 8, segments start to shift between runs.

![Choosing k: inertia, silhouette and stability](figures/cc_choose_k.png)

### The six segments

| # | Segment | Card holders | What sets them apart | Months paid in full | Possible actions for an issuer |
|---|---|---|---|---|---|
| 1 | Cash-advance users | 2,086 | No purchases, regular cash advances, 67% utilisation | 3% | Affordability checks; a cheaper instalment loan instead of repeated cash advances |
| 2 | Dormant cards | 1,115 | Barely used, near-zero balance | 23% | Activation offer or a lower-fee card |
| 3 | One-off revolvers | 1,376 | Occasional one-off purchases, carry a balance (47% utilisation) | 5% | Instalment plans for large purchases; payment reminders |
| 4 | Instalment shoppers | 1,771 | Frequent instalment purchases, low balance, lowest limits | 30% | Merchant instalment plans; limit reviews as the relationship grows |
| 5 | Heavy all-round users | 1,121 | Highest balances, use the card for everything including cash | 4% | Watch for rising utilisation; debt consolidation; avoid pushing more credit |
| 6 | High-spend transactors | 1,480 | Highest spending and limits, low utilisation | 28% | Premium rewards cards; focus on keeping them |

![What sets each segment apart](figures/cc_segment_profiles.png)

### Do the segments mean anything?

The model never saw repayment data, so repayment makes a fair test. If the segments only reflected the shape of the data, they would not differ on it.

| Held-out column | Effect size (eta squared) | Best of 200 random segmentations |
|---|---|---|
| Share of months paid in full | **0.16** | below 0.005 |
| Payments ÷ minimum payments | **0.16** | below 0.005 |
| Tenure | 0.02 | below 0.005 |

![Repayment by segment, which was not used for clustering](figures/cc_heldout_repayment.png)

### What I found

- **Spending and borrowing patterns predict repayment habits.** The segments split cleanly into transactors, who mostly clear their balance (segments 4 and 6), and revolvers, who carry one (1, 3 and 5). Among revolvers, the median payment is only just above the minimum.
- **Low silhouette does not mean useless segments.** The borders overlap a lot, but the segments are stable and they pass the held-out test.
- **Two standard tools broke on this data, for clear reasons.** BIC kept rewarding more Gaussian Mixture components because many card holders sit at exactly zero on several features, which a Gaussian can fit with almost no spread. DBSCAN found no gaps to separate.
- **The most profitable segments can be the most vulnerable.** Cash-advance users and heavy all-round users pay close to the minimum and rely on expensive cash. The notebook has a section on responsible use, including fairness checks of the kind MAS's FEAT principles describe.

### Limitations

- Silhouette 0.27: the segments are a useful simplification of a continuum, and many card holders sit near a border.
- The source does not name the bank, country or currency, and some columns (such as minimum payments) are loosely defined.
- There is no default or profit column, so the test shows that segments differ in repayment habits, not that they predict losses.

## Part 2: mall customers

Notebook: [`notebooks/customer_segmentation.ipynb`](notebooks/customer_segmentation.ipynb).

![Customer segments found by K-Means](figures/segments.png)

### Method

1. **Explore the data.** Income and spending are uncorrelated overall (0.01), but the scatter plot shows five clear groups. Age has a moderate negative link with spending: nobody over 40 has a spending score above 60.
2. **Prepare features.** Cluster on age, income and spending, standardised so no feature dominates. Gender is left out on purpose: men and women look almost identical on the other features, and building financial segments on gender raises fairness problems. It is used afterwards only to describe each segment.
3. **Compare five algorithms**, each tuned in its own way: K-Means (silhouette over *k*), hierarchical clustering (Ward dendrogram), DBSCAN (k-distance plot and grid search, capped at 10% noise), Affinity Propagation (preference search) and a Gaussian Mixture Model (BIC).
4. **Check stability** across random seeds and random 80% samples of the customers.
5. **Profile the segments** and interpret them for financial services.

### Results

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

### The six segments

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

### Limitations

- 200 customers and three features is enough to show the method, not to run a real segmentation. That is why Part 1 uses card data with balances, purchases and repayments.
- The spending score is assigned by the mall and its exact definition is unknown. The fintech interpretations above are illustrations, not findings about credit risk.
- Silhouette scores around 0.43 mean the segments are reasonably but not sharply separated. Customers near a boundary could reasonably belong to either side.

## Comparing the two

| | Mall customers | Credit card holders |
|---|---|---|
| Customers × features | 200 × 3 | 8,949 × 12 |
| Best silhouette | 0.43 | 0.27 |
| Agreement between top models (ARI) | 0.89 to 0.98 | 0.52 to 0.71 |
| How k was chosen | Silhouette peak | Stability (silhouette was flat) |
| Evidence the segments are real | Models agree | Stable, and they predict held-out repayment |

Real customer data is far less tidy than the classroom dataset. The segments are still useful, but justifying them takes more than a silhouette score.

## Running it

```bash
git clone https://github.com/isoh375/customer-segmentation.git
cd customer-segmentation
python -m venv venv
venv\Scripts\activate        # on macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Then open either notebook in `notebooks/`. The mall notebook runs in under a minute on a laptop, and the credit card notebook in about two and a half minutes. Both write their figures to `figures/`.

## Repository layout

```
├── data/
│   ├── credit_card.csv                    # 8,950 card holders (see data/README.md)
│   └── customers.csv                      # 200 mall customers
├── notebooks/
│   ├── credit_card_segmentation.ipynb     # Part 1
│   └── customer_segmentation.ipynb        # Part 2
├── figures/                               # charts used in this README (cc_ = credit card)
└── requirements.txt
```
