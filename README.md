# Predicting Credit Card Default: Random Forest vs. Logistic Regression

Can we predict which credit card clients will default on next month's payment? This project builds and compares two classification models in R on 30,000 Taiwanese credit card clients, and tests whether the difference in their performance is statistically significant.

📄 **[View the full report](credit-card-default.md)**

---

## Key Results

| Model | AUC (test set) | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| Logistic Regression | 0.XX | 0.XX | 0.XX | 0.XX |
| Random Forest (tuned) | 0.XX | 0.XX | 0.XX | 0.XX |

- **DeLong test:** Z = X.XX, p = X.XXX → *[state whether the AUC difference is significant]*
- **Top predictors:** *[e.g., most recent repayment status, credit limit, bill amount]*
- **Takeaway:** *[one sentence a hiring manager can remember, e.g. "Random Forest caught more defaulters at the same false-alarm rate, which matters because a missed default costs more than a declined good customer."]*

![ROC comparison](roc-comparison.png)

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

References

Data

    * Yeh, I.-C. (2009). Default of credit card clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

    * Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473–2480. https://doi.org/10.1016/j.eswa.2007.12.020

Methods

    * Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324

    * DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. Biometrics, 44(3), 837–845. https://doi.org/10.2307/2531595

Software

    * R Core Team. (2024). R: A language and environment for statistical computing. R Foundation for Statistical Computing. https://www.R-project.org/

    * Liaw, A., & Wiener, M. (2002). Classification and regression by randomForest. R News, 2(3), 18–22.

    * Robin, X., Turck, N., Hainard, A., Tiberti, N., Lisacek, F., Sanchez, J.-C., & Müller, M. (2011). pROC: An open-source package for R and S+ to analyze and compare ROC curves. BMC Bioinformatics, 12, 77. https://doi.org/10.1186/1471-2105-12-77 

## Author

**Chloe Nguyen** · Data Analytics student
[LinkedIn](https://linkedin.com/in/your-profile)
