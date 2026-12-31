# Predicting Credit Card Default: Random Forest vs. Logistic Regression

Can we predict which credit card clients will default on next month's payment? This project builds and compares two classification models in R on 30,000 Taiwanese credit card clients, and tests whether the difference in their performance is statistically significant.

📄 **[View the full report](analysis/credit-card-default.md)**

---

## Key Results

| Model | AUC (test set) | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| Logistic Regression | 0.XX | 0.XX | 0.XX | 0.XX |
| Random Forest (tuned) | 0.XX | 0.XX | 0.XX | 0.XX |

- **DeLong test:** Z = X.XX, p = X.XXX → *[state whether the AUC difference is significant]*
- **Top predictors:** *[e.g., most recent repayment status, credit limit, bill amount]*
- **Takeaway:** *[one sentence a hiring manager can remember, e.g. "Random Forest caught more defaulters at the same false-alarm rate, which matters because a missed default costs more than a declined good customer."]*

![ROC comparison](figures/roc_comparison.png)

---

## Data

- **Source:** [Default of Credit Card Clients, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh & Lien, 2009)
- **Size:** 30,000 clients × 25 variables
- **Target:** `default` (1 = defaulted on next month's payment)
- **Features:** credit limit, demographics, 6 months of repayment status, bill amounts, and payment amounts
- `ID` was excluded from modeling.

## Methods

1. **Data preparation:** import, check structure and missingness, recode categorical variables
2. **Train/test split:** 80/20
3. **Logistic Regression:** baseline model; predicted probabilities on the test set
4. **Random Forest:** tuned `mtry` and the classification threshold
5. **Evaluation:** confusion matrices, accuracy, sensitivity, specificity
6. **Model comparison:** ROC curves and the DeLong test for correlated AUCs (`pROC`)

## Repository Structure

```
├── README.md
├── data/
│   └── UCI_Credit_Card.csv
├── analysis/
│   ├── credit-card-default.Rmd   # source code
│   └── credit-card-default.md    # rendered report (viewable on GitHub)
└── figures/
    └── roc_comparison.png
```

## How to Reproduce

```r
install.packages(c("tidyverse", "randomForest", "caret", "pROC", "rmarkdown"))
rmarkdown::render("analysis/credit-card-default.Rmd")
```

Results use `set.seed(XXX)` for reproducibility.

## Tools

R · R Markdown · randomForest · caret · pROC · tidyverse

## Author

**Chloe Nguyen** · Data Analytics student
[LinkedIn](https://linkedin.com/in/your-profile)
