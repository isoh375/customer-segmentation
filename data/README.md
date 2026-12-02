# Data

## customers.csv

200 shopping mall customers with five columns:

| Column | Description |
|---|---|
| `CustomerID` | Unique customer number |
| `Gender` | Male or Female |
| `Age` | Age in years |
| `Income (k$)` | Annual income in thousands of dollars |
| `How Much They Spend` | Spending score from 1 to 100 given by the mall, based on how much the customer spends there |

The file was supplied with the original coursework. It matches the widely used public "Mall Customers" dataset, with two columns renamed.

## credit_card.csv

About 9,000 active credit card holders, summarised over six months, with 18 columns. It is the public [Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata) from Kaggle (file `CC GENERAL.csv`, released under CC0: Public Domain), saved here unchanged under a new name.

| Column | Description |
|---|---|
| `CUST_ID` | Card holder ID |
| `BALANCE` | Balance left on the account |
| `BALANCE_FREQUENCY` | How often the balance is updated, 0 to 1 |
| `PURCHASES` | Total amount of purchases |
| `ONEOFF_PURCHASES` | Amount of one-off (single payment) purchases |
| `INSTALLMENTS_PURCHASES` | Amount of purchases paid in instalments |
| `CASH_ADVANCE` | Amount taken as cash advances |
| `PURCHASES_FREQUENCY` | How often purchases are made, 0 to 1 |
| `ONEOFF_PURCHASES_FREQUENCY` | How often one-off purchases are made, 0 to 1 |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | How often instalment purchases are made, 0 to 1 |
| `CASH_ADVANCE_FREQUENCY` | How often cash advances are taken, 0 to 1 |
| `CASH_ADVANCE_TRX` | Number of cash advance transactions |
| `PURCHASES_TRX` | Number of purchase transactions |
| `CREDIT_LIMIT` | Credit limit |
| `PAYMENTS` | Total amount paid |
| `MINIMUM_PAYMENTS` | Total minimum payments due |
| `PRC_FULL_PAYMENT` | Share of months in which the full balance was paid, 0 to 1 |
| `TENURE` | Months the card has been held, 6 to 12 |

The source does not say which bank, country or currency the data comes from, and gives only one-line definitions of each column, so some (such as `MINIMUM_PAYMENTS`) are open to interpretation. Known quirks, handled in the notebook:

- 1 row has no `CREDIT_LIMIT` and 313 have no `MINIMUM_PAYMENTS`.
- 8 rows have a `CASH_ADVANCE_FREQUENCY` above 1.
- In 19 rows, one-off and instalment purchases do not add up to `PURCHASES`.
