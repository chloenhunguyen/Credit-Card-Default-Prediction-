Predicting Credit Card Payment Default: Final Project (Stages 1-4)
================
Huynh Nhu Nguyen
Fall 2026

# Stage 1: Logistic Regression (Project 1)

## Purpose

This R Markdown reproduces the data cleaning, exploratory analysis,
first logistic regression model and test-set evaluation. Put
`UCI_Credit_Card.csv` in the same folder as this `.Rmd` file before
knitting to Word.

``` r
#install.packages(c("ggplot2", "pROC", "knitr"))

library(ggplot2)
library(pROC)
library(knitr)
set.seed(123)
```

## Import and inspect the data

``` r
dat <- read.csv("UCI_Credit_Card.csv", check.names = TRUE)
names(dat)[names(dat) == "default.payment.next.month"] <- "default"
dim(dat)
```

    ## [1] 30000    25

``` r
names(dat)
```

    ##  [1] "ID"        "LIMIT_BAL" "SEX"       "EDUCATION" "MARRIAGE"  "AGE"      
    ##  [7] "PAY_0"     "PAY_2"     "PAY_3"     "PAY_4"     "PAY_5"     "PAY_6"    
    ## [13] "BILL_AMT1" "BILL_AMT2" "BILL_AMT3" "BILL_AMT4" "BILL_AMT5" "BILL_AMT6"
    ## [19] "PAY_AMT1"  "PAY_AMT2"  "PAY_AMT3"  "PAY_AMT4"  "PAY_AMT5"  "PAY_AMT6" 
    ## [25] "default"

``` r
sum(is.na(dat))
```

    ## [1] 0

``` r
length(unique(dat$ID))
```

    ## [1] 30000

``` r
table(dat$default)
```

    ## 
    ##     0     1 
    ## 23364  6636

``` r
prop.table(table(dat$default))
```

    ## 
    ##      0      1 
    ## 0.7788 0.2212

## Prepare the predictors

The `ID` column is only an identifier. Unspecified education codes `0`,
`5`, and `6` are grouped as `4` (other/unknown), and unknown marital
code `0` is grouped as `3` (other/unknown). These are explicit grouping
choices rather than additional observed categories. Dollar amounts are
divided by 10,000 for easier interpretation of the coefficients.
Repayment status (`PAY_0`, `PAY_2`–`PAY_6`) remains numeric, so each
unit is interpreted as a one-step shift in the supplied code scale.

``` r
dat$ID <- NULL
dat$EDUCATION[dat$EDUCATION %in% c(0, 5, 6)] <- 4
dat$MARRIAGE[dat$MARRIAGE == 0] <- 3
dat$SEX <- factor(dat$SEX, levels=c(1,2))
dat$EDUCATION <- factor(dat$EDUCATION, levels=c(1,2,3,4))
dat$MARRIAGE <- factor(dat$MARRIAGE, levels=c(1,2,3))
amount_vars <- c("LIMIT_BAL", paste0("BILL_AMT",1:6), paste0("PAY_AMT",1:6))
dat[amount_vars] <- dat[amount_vars] / 10000
stopifnot(!anyNA(dat), all(dat$default %in% c(0,1)))
```

## Exploratory data analysis

``` r
knitr::kable(data.frame(class=c("No default (0)","Default (1)"),
 count=as.integer(table(dat$default)), share=round(100*as.vector(prop.table(table(dat$default))),2)))
```

| class          | count | share |
|:---------------|------:|------:|
| No default (0) | 23364 | 77.88 |
| Default (1)    |  6636 | 22.12 |

``` r
ggplot(dat, aes(x=factor(default))) +
 geom_bar(fill="#294D70") + labs(x="Default next month", y="Customers", title="Distribution of defaults") + theme_minimal()
```

![](credit-card-default_files/figure-gfm/s1-eda-1.png)<!-- -->

``` r
aggregate(PAY_0 ~ default, data=dat, mean)
```

    ##   default      PAY_0
    ## 1       0 -0.2112224
    ## 2       1  0.6681736

``` r
aggregate(LIMIT_BAL ~ default, data=dat, median)
```

    ##   default LIMIT_BAL
    ## 1       0        15
    ## 2       1         9

## Stratified train-test split

Use 80% for training and 20% for testing. Splitting within each outcome
class preserves approximately the same default proportion in both sets.
**Note:** R and Python use different random-number generators; even with
seed 123, exact row assignments and numerical results may differ
slightly from the accompanying Word report, which was calculated in
Python.

``` r
set.seed(123)
idx0 <- which(dat$default == 0)
idx1 <- which(dat$default == 1)
train_idx <- sort(c(sample(idx0, size=round(.8*length(idx0))),
                    sample(idx1, size=round(.8*length(idx1)))))
train <- dat[train_idx, ]
test <- dat[-train_idx, ]
table(train$default)
```

    ## 
    ##     0     1 
    ## 18691  5309

``` r
table(test$default)
```

    ## 
    ##    0    1 
    ## 4673 1327

## Model 1: Logistic regression

The outcome is binary, so a binomial generalized linear model estimates
the log-odds of default. The model uses all 23 supplied predictor
fields; factors are expanded into indicator variables automatically.
Values in the coefficient table are associations rather than causal
effects.

``` r
model1 <- glm(default ~ ., data=train, family=binomial(link="logit"))
model_summary <- summary(model1)
model_summary
```

    ## 
    ## Call:
    ## glm(formula = default ~ ., family = binomial(link = "logit"), 
    ##     data = train)
    ## 
    ## Coefficients:
    ##               Estimate Std. Error z value Pr(>|z|)    
    ## (Intercept) -1.0288713  0.0965830 -10.653  < 2e-16 ***
    ## LIMIT_BAL   -0.0065526  0.0017499  -3.745 0.000181 ***
    ## SEX2        -0.0973931  0.0343984  -2.831 0.004636 ** 
    ## EDUCATION2  -0.0495451  0.0397827  -1.245 0.212987    
    ## EDUCATION3  -0.1076068  0.0534350  -2.014 0.044032 *  
    ## EDUCATION4  -1.0775917  0.2050983  -5.254 1.49e-07 ***
    ## MARRIAGE2   -0.1925359  0.0385617  -4.993 5.95e-07 ***
    ## MARRIAGE3   -0.1836999  0.1481843  -1.240 0.215097    
    ## AGE          0.0058238  0.0020788   2.801 0.005087 ** 
    ## PAY_0        0.5765344  0.0197749  29.155  < 2e-16 ***
    ## PAY_2        0.0907344  0.0225819   4.018 5.87e-05 ***
    ## PAY_3        0.0667021  0.0253846   2.628 0.008597 ** 
    ## PAY_4        0.0189300  0.0282202   0.671 0.502352    
    ## PAY_5        0.0480854  0.0300111   1.602 0.109099    
    ## PAY_6       -0.0044014  0.0246928  -0.178 0.858528    
    ## BILL_AMT1   -0.0620649  0.0131298  -4.727 2.28e-06 ***
    ## BILL_AMT2    0.0249593  0.0172534   1.447 0.148000    
    ## BILL_AMT3    0.0226227  0.0145678   1.553 0.120440    
    ## BILL_AMT4   -0.0124017  0.0151838  -0.817 0.414059    
    ## BILL_AMT5    0.0007979  0.0181347   0.044 0.964907    
    ## BILL_AMT6    0.0164843  0.0141536   1.165 0.244153    
    ## PAY_AMT1    -0.1377961  0.0260693  -5.286 1.25e-07 ***
    ## PAY_AMT2    -0.1089655  0.0241735  -4.508 6.56e-06 ***
    ## PAY_AMT3     0.0011498  0.0171237   0.067 0.946463    
    ## PAY_AMT4    -0.0432507  0.0196719  -2.199 0.027906 *  
    ## PAY_AMT5    -0.0388572  0.0199704  -1.946 0.051686 .  
    ## PAY_AMT6    -0.0204923  0.0146288  -1.401 0.161268    
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
    ## 
    ## (Dispersion parameter for binomial family taken to be 1)
    ## 
    ##     Null deviance: 25365  on 23999  degrees of freedom
    ## Residual deviance: 22258  on 23973  degrees of freedom
    ## AIC: 22312
    ## 
    ## Number of Fisher Scoring iterations: 6

``` r
coef_tbl <- data.frame(Predictor=names(coef(model1)),
 Coefficient=unname(coef(model1)),
 OddsRatio=unname(exp(coef(model1))),
 p_value=unname(coef(model_summary)[,4]))
knitr::kable(coef_tbl, digits=4, caption="Logistic regression coefficients and odds ratios")
```

| Predictor   | Coefficient | OddsRatio | p_value |
|:------------|------------:|----------:|--------:|
| (Intercept) |     -1.0289 |    0.3574 |  0.0000 |
| LIMIT_BAL   |     -0.0066 |    0.9935 |  0.0002 |
| SEX2        |     -0.0974 |    0.9072 |  0.0046 |
| EDUCATION2  |     -0.0495 |    0.9517 |  0.2130 |
| EDUCATION3  |     -0.1076 |    0.8980 |  0.0440 |
| EDUCATION4  |     -1.0776 |    0.3404 |  0.0000 |
| MARRIAGE2   |     -0.1925 |    0.8249 |  0.0000 |
| MARRIAGE3   |     -0.1837 |    0.8322 |  0.2151 |
| AGE         |      0.0058 |    1.0058 |  0.0051 |
| PAY_0       |      0.5765 |    1.7799 |  0.0000 |
| PAY_2       |      0.0907 |    1.0950 |  0.0001 |
| PAY_3       |      0.0667 |    1.0690 |  0.0086 |
| PAY_4       |      0.0189 |    1.0191 |  0.5024 |
| PAY_5       |      0.0481 |    1.0493 |  0.1091 |
| PAY_6       |     -0.0044 |    0.9956 |  0.8585 |
| BILL_AMT1   |     -0.0621 |    0.9398 |  0.0000 |
| BILL_AMT2   |      0.0250 |    1.0253 |  0.1480 |
| BILL_AMT3   |      0.0226 |    1.0229 |  0.1204 |
| BILL_AMT4   |     -0.0124 |    0.9877 |  0.4141 |
| BILL_AMT5   |      0.0008 |    1.0008 |  0.9649 |
| BILL_AMT6   |      0.0165 |    1.0166 |  0.2442 |
| PAY_AMT1    |     -0.1378 |    0.8713 |  0.0000 |
| PAY_AMT2    |     -0.1090 |    0.8968 |  0.0000 |
| PAY_AMT3    |      0.0011 |    1.0012 |  0.9465 |
| PAY_AMT4    |     -0.0433 |    0.9577 |  0.0279 |
| PAY_AMT5    |     -0.0389 |    0.9619 |  0.0517 |
| PAY_AMT6    |     -0.0205 |    0.9797 |  0.1613 |

Logistic regression coefficients and odds ratios

## Test-set performance

A threshold of 0.50 classifies probabilities as `1` (default). Evaluate
recall and ROC-AUC as well as overall accuracy because the response is
imbalanced.

``` r
test_prob <- predict(model1,newdata=test,type="response")
test_pred <- ifelse(test_prob >= .50,1,0)
cm <- table(Actual=factor(test$default,levels=c(0,1)),
            Predicted=factor(test_pred,levels=c(0,1)))
cm
```

    ##       Predicted
    ## Actual    0    1
    ##      0 4543  130
    ##      1 1003  324

``` r
TN <- cm["0","0"]; FP <- cm["0","1"]
FN <- cm["1","0"]; TP <- cm["1","1"]
metrics <- data.frame(
 Accuracy=(TP+TN)/sum(cm),
 Precision=ifelse(TP+FP>0,TP/(TP+FP),NA_real_),
 Recall=TP/(TP+FN),
 Specificity=TN/(TN+FP),
 ROC_AUC=as.numeric(auc(roc(test$default,test_prob,levels=c(0,1),direction="<",quiet=TRUE))),
 Majority_Baseline_Accuracy=mean(test$default==0))
knitr::kable(metrics,digits=4)
```

| Accuracy | Precision | Recall | Specificity | ROC_AUC | Majority_Baseline_Accuracy |
|---------:|----------:|-------:|------------:|--------:|---------------------------:|
|   0.8112 |    0.7137 | 0.2442 |      0.9722 |  0.7314 |                     0.7788 |

``` r
roc_obj <- roc(test$default,test_prob,levels=c(0,1),direction="<",quiet=TRUE)
plot(roc_obj,main="Test-set ROC curve",col="#294D70", lwd=2)
abline(a=0,b=1,lty=2,col="gray")
```

![](credit-card-default_files/figure-gfm/s1-evaluation-1.png)<!-- -->

## Discussion notes

Interpret odds ratios while holding other predictors fixed, and remember
that a one-unit increase in `LIMIT_BAL` represents 10,000 currency
units. The threshold 0.50 is a simple baseline, not a selected optimal
threshold. Review the confusion matrix, especially missed defaults (FN),
before making conclusions.

# Stage 2: Random Forest (Project 2)

## Import and inspect the data

``` r
dat <- read.csv("UCI_Credit_Card.csv")
names(dat)[names(dat) == "default.payment.next.month"] <- "default"

dim(dat)
```

    ## [1] 30000    25

``` r
names(dat)
```

    ##  [1] "ID"        "LIMIT_BAL" "SEX"       "EDUCATION" "MARRIAGE"  "AGE"      
    ##  [7] "PAY_0"     "PAY_2"     "PAY_3"     "PAY_4"     "PAY_5"     "PAY_6"    
    ## [13] "BILL_AMT1" "BILL_AMT2" "BILL_AMT3" "BILL_AMT4" "BILL_AMT5" "BILL_AMT6"
    ## [19] "PAY_AMT1"  "PAY_AMT2"  "PAY_AMT3"  "PAY_AMT4"  "PAY_AMT5"  "PAY_AMT6" 
    ## [25] "default"

``` r
sum(is.na(dat))
```

    ## [1] 0

``` r
length(unique(dat$ID))
```

    ## [1] 30000

``` r
table(dat$default)
```

    ## 
    ##     0     1 
    ## 23364  6636

``` r
prop.table(table(dat$default))
```

    ## 
    ##      0      1 
    ## 0.7788 0.2212

### 1. Split the data

Use the same training and testing sets for Logistic Regression and
Random Forest. The split is stratified to preserve the proportion of
default and non-default cases.

``` r
set.seed(123)

# Split each outcome group: 80% training, 20% testing
train_id <- unlist(lapply(split(seq_len(nrow(dat)), dat$default), function(x) {
  sample(x, floor(0.8 * length(x)))
}))

# Remove ID because it is only an identifier, not a useful predictor
model_data <- dat[, !names(dat) %in% "ID"]

train <- model_data[train_id, ]
test <- model_data[-train_id, ]
```

### 2. Logistic Regression

Train Logistic Regression first so that `test_prob` can be used later to
compare its performance with Random Forest.

``` r
logit_model <- glm(default ~ ., data = train, family = binomial)

# Predicted probability of default for the test set
test_prob <- predict(logit_model, newdata = test, type = "response")
```

### 3. Random Forest Model

#### 3.1. Prepare the data

``` r
# Check required objects
required <- c("train", "test", "test_prob")
missing <- required[!vapply(required, exists, logical(1))]

if (length(missing) > 0) {
  stop("Missing objects: ", paste(missing, collapse = ", "))
}

# Check outcome and predicted probabilities
if (!all(c("default") %in% names(train)) ||
    !"default" %in% names(test)) {
  stop("Both datasets must contain 'default'.")
}

if (length(test_prob) != nrow(test) ||
    anyNA(test_prob) ||
    any(!is.finite(test_prob)) ||
    any(test_prob < 0 | test_prob > 1)) {
  stop("Invalid test_prob.")
}

if (anyNA(train$default) || anyNA(test$default) ||
    !all(train$default %in% c(0, 1)) ||
    !all(test$default %in% c(0, 1))) {
  stop("'default' must contain only 0 and 1.")
}

if (!setequal(names(train), names(test))) {
  stop("Train and test must have the same columns.")
}

test <- test[, names(train), drop = FALSE]

# Convert the outcome to a factor for Random Forest
train_rf <- train
test_rf <- test

train_rf$default <- factor(train_rf$default,
                           levels = c(0, 1),
                           labels = c("No", "Yes"))

test_rf$default <- factor(test_rf$default,
                          levels = c(0, 1),
                          labels = c("No", "Yes"))

p <- ncol(train_rf) - 1
if (p < 1) stop("At least one predictor is required.")
```

#### 3.2. Tune mtry using out-of-bag (OOB) error

The test data are not used to tune the model.

``` r
mtry_grid <- c(3, 5, 7, 9, 12)
mtry_grid <- mtry_grid[mtry_grid <= p]

if (length(mtry_grid) == 0) {
  mtry_grid <- max(1, floor(sqrt(p)))
}

oob_error <- sapply(mtry_grid, function(m) {
  set.seed(123)
  model <- randomForest(default ~ ., data = train_rf,
                        ntree = 300, mtry = m)
  tail(model$err.rate[, "OOB"], 1)
})

tune_tbl <- data.frame(
  mtry = mtry_grid,
  OOB_error = round(oob_error, 4)
)

kable(tune_tbl, caption = "OOB error by mtry")
```

| mtry | OOB_error |
|-----:|----------:|
|    3 |    0.1826 |
|    5 |    0.1825 |
|    7 |    0.1824 |
|    9 |    0.1839 |
|   12 |    0.1834 |

OOB error by mtry

``` r
best_mtry <- mtry_grid[which.min(oob_error)]
best_mtry
```

    ## [1] 7

#### 3.3. Train the final Random Forest model

``` r
set.seed(123)

rf_final <- randomForest(
  default ~ ., data = train_rf,
  ntree = 500,
  mtry = best_mtry,
  importance = TRUE
)

rf_final
```

    ## 
    ## Call:
    ##  randomForest(formula = default ~ ., data = train_rf, ntree = 500,      mtry = best_mtry, importance = TRUE) 
    ##                Type of random forest: classification
    ##                      Number of trees: 500
    ## No. of variables tried at each split: 7
    ## 
    ##         OOB estimate of  error rate: 18.16%
    ## Confusion matrix:
    ##        No  Yes class.error
    ## No  17662 1029  0.05505323
    ## Yes  3329 1979  0.62716654

#### 3.4. Variable importance

``` r
imp <- as.data.frame(importance(rf_final))
imp$Variable <- rownames(imp)
imp <- imp[order(-imp$MeanDecreaseGini), ]

top_imp <- head(imp, 10)

kable(top_imp, digits = 2, row.names = FALSE,
      caption = "Top 10 variables by mean decrease in Gini")
```

|     No |    Yes | MeanDecreaseAccuracy | MeanDecreaseGini | Variable  |
|-------:|-------:|---------------------:|-----------------:|:----------|
| 111.67 |  96.88 |               174.81 |           873.26 | PAY_0     |
|  26.16 |   2.69 |                24.85 |           521.12 | AGE       |
|  31.81 |  18.27 |                44.71 |           513.31 | BILL_AMT1 |
|  46.53 | -11.26 |                51.43 |           448.06 | BILL_AMT2 |
|  22.23 |  20.44 |                30.15 |           444.47 | LIMIT_BAL |
|  34.47 |  -4.21 |                37.31 |           420.38 | PAY_AMT1  |
|  48.94 |  -8.94 |                54.60 |           414.11 | BILL_AMT3 |
|  41.11 |  10.23 |                48.76 |           406.73 | PAY_2     |
|  38.39 |   3.41 |                49.18 |           404.41 | BILL_AMT6 |
|  45.17 |  -7.45 |                51.08 |           397.39 | BILL_AMT4 |

Top 10 variables by mean decrease in Gini

``` r
ggplot(top_imp, aes(x = reorder(Variable, MeanDecreaseGini),
                    y = MeanDecreaseGini)) +
  geom_col(fill = "#294D70") +
  coord_flip() +
  labs(x = NULL, y = "Mean decrease in Gini",
       title = "Top 10 Predictors (Random Forest)") +
  theme_minimal()
```

![](credit-card-default_files/figure-gfm/s2-variable-importance-1.png)<!-- -->

#### 3.5. Select a classification threshold using OOB predictions

The threshold is selected using training data only.

``` r
oob_prob <- rf_final$votes[, "Yes"]

roc_oob <- roc(train_rf$default, oob_prob,
               levels = c("No", "Yes"),
               direction = "<", quiet = TRUE)

best_thr <- as.numeric(coords(
  roc_oob, x = "best", best.method = "youden",
  ret = "threshold"
)[1, "threshold"])

best_thr
```

    ## [1] 0.2648828

#### 3.6. Evaluate the models on the test set

``` r
rf_prob <- predict(rf_final, newdata = test_rf, type = "prob")[, "Yes"]
actual <- test_rf$default

# Calculate classification metrics
eval_model <- function(prob, actual, threshold, model_name) {
  predicted <- factor(ifelse(prob >= threshold, "Yes", "No"),
                      levels = c("No", "Yes"))
  cm <- table(Actual = actual, Predicted = predicted)

  TN <- cm["No", "No"]
  FP <- cm["No", "Yes"]
  FN <- cm["Yes", "No"]
  TP <- cm["Yes", "Yes"]

  divide <- function(x, y) if (y == 0) NA_real_ else x / y

  data.frame(
    Model = model_name,
    Threshold = round(threshold, 3),
    Accuracy = divide(TP + TN, sum(cm)),
    Precision = divide(TP, TP + FP),
    Recall = divide(TP, TP + FN),
    Specificity = divide(TN, TN + FP),
    TP = TP, FN = FN, FP = FP, TN = TN
  )
}

results <- rbind(
  eval_model(test_prob, actual, 0.50, "Logistic (0.50)"),
  eval_model(rf_prob, actual, 0.50, "Random Forest (0.50)"),
  eval_model(rf_prob, actual, best_thr, "Random Forest (Tuned)")
)

kable(results, digits = 4, caption = "Test-set model comparison")
```

| Model | Threshold | Accuracy | Precision | Recall | Specificity | TP | FN | FP | TN |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic (0.50) | 0.500 | 0.8110 | 0.7146 | 0.2432 | 0.9724 | 323 | 1005 | 129 | 4544 |
| Random Forest (0.50) | 0.500 | 0.8209 | 0.6680 | 0.3788 | 0.9465 | 503 | 825 | 250 | 4423 |
| Random Forest (Tuned) | 0.265 | 0.7517 | 0.4545 | 0.6099 | 0.7920 | 810 | 518 | 972 | 3701 |

Test-set model comparison

#### 3.7. ROC curve comparison and DeLong test

``` r
roc_logistic <- roc(actual, test_prob,
                    levels = c("No", "Yes"),
                    direction = "<", quiet = TRUE)

roc_rf <- roc(actual, rf_prob,
              levels = c("No", "Yes"),
              direction = "<", quiet = TRUE)

plot(roc_logistic, col = "gray40", lwd = 2,
     main = "Test-set ROC: Logistic Regression vs Random Forest")

plot(roc_rf, col = "#294D70", lwd = 2, add = TRUE)

legend("bottomright",
       legend = c(
         sprintf("Logistic (AUC = %.3f)", as.numeric(auc(roc_logistic))),
         sprintf("Random Forest (AUC = %.3f)", as.numeric(auc(roc_rf)))
       ),
       col = c("gray40", "#294D70"), lwd = 2, bty = "n")
```

![](credit-card-default_files/figure-gfm/s2-roc-comparison-1.png)<!-- -->

``` r
roc.test(roc_logistic, roc_rf, method = "delong")
```

    ## 
    ##  DeLong's test for two correlated ROC curves
    ## 
    ## data:  roc_logistic and roc_rf
    ## Z = -5.4934, p-value = 3.943e-08
    ## alternative hypothesis: true difference in AUC is not equal to 0
    ## 95 percent confidence interval:
    ##  -0.05587183 -0.02648719
    ## sample estimates:
    ## AUC of roc1 AUC of roc2 
    ##   0.7294633   0.7706428

# Stage 3: PCA + Logistic Regression (Project 3)

### 1. Objective

This analysis examines whether PCA reduces correlated financial
predictors while maintaining predictive performance.

``` r
# install.packages(c('randomForest','pROC','knitr','ggplot2'))
library(randomForest)
library(pROC)
library(knitr)
library(ggplot2)
set.seed(123)
d <- read.csv('UCI_Credit_Card.csv')
d$ID <- NULL
y <- 'default.payment.next.month'
stopifnot(!anyNA(d))
# Stratified split; all models use identical test records.
idx <- unlist(lapply(split(seq_len(nrow(d)), d[[y]]), function(i) sample(i, floor(.8*length(i)))))
train <- d[idx, ]; test <- d[-idx, ]
B <- paste0('BILL_AMT',1:6); P <- paste0('PAY_AMT',1:6)
```

### 2. Correlation analysis

Monthly balances and payments are examined separately using training
data only.

``` r
kable(round(cor(train[B]),3))
```

|           | BILL_AMT1 | BILL_AMT2 | BILL_AMT3 | BILL_AMT4 | BILL_AMT5 | BILL_AMT6 |
|:----------|----------:|----------:|----------:|----------:|----------:|----------:|
| BILL_AMT1 |     1.000 |     0.952 |     0.902 |     0.862 |     0.832 |     0.806 |
| BILL_AMT2 |     0.952 |     1.000 |     0.938 |     0.893 |     0.862 |     0.836 |
| BILL_AMT3 |     0.902 |     0.938 |     1.000 |     0.930 |     0.891 |     0.858 |
| BILL_AMT4 |     0.862 |     0.893 |     0.930 |     1.000 |     0.941 |     0.902 |
| BILL_AMT5 |     0.832 |     0.862 |     0.891 |     0.941 |     1.000 |     0.947 |
| BILL_AMT6 |     0.806 |     0.836 |     0.858 |     0.902 |     0.947 |     1.000 |

``` r
kable(round(cor(train[P]),3))
```

|          | PAY_AMT1 | PAY_AMT2 | PAY_AMT3 | PAY_AMT4 | PAY_AMT5 | PAY_AMT6 |
|:---------|---------:|---------:|---------:|---------:|---------:|---------:|
| PAY_AMT1 |    1.000 |    0.342 |    0.286 |    0.218 |    0.135 |    0.178 |
| PAY_AMT2 |    0.342 |    1.000 |    0.270 |    0.196 |    0.119 |    0.186 |
| PAY_AMT3 |    0.286 |    0.270 |    1.000 |    0.234 |    0.163 |    0.168 |
| PAY_AMT4 |    0.218 |    0.196 |    0.234 |    1.000 |    0.152 |    0.161 |
| PAY_AMT5 |    0.135 |    0.119 |    0.163 |    0.152 |    1.000 |    0.153 |
| PAY_AMT6 |    0.178 |    0.186 |    0.168 |    0.161 |    0.153 |    1.000 |

### 3. Principal component analysis

Standardize the financial variables and retain the smallest number of
components explaining at least 90% of variance. Keep other predictors as
recorded, consistent with Project 2.

``` r
prepare <- function(a,b,reduce=TRUE) {
  info <- list()
  if(reduce) for(g in c('Bill','Pay')) {
    vars <- if(g=='Bill') B else P
    pc <- prcomp(a[vars],center=TRUE,scale.=TRUE)
    v <- pc$sdev^2/sum(pc$sdev^2)
    k <- which(cumsum(v)>=.9)[1]
    scores <- function(z) {
      s <- as.data.frame(predict(pc,z[vars])[,seq_len(k),drop=FALSE])
      names(s) <- paste0(g,'_PC',seq_len(k))
      cbind(z[,!names(z)%in%vars,drop=FALSE],s)
    }
    a <- scores(a); b <- scores(b)
    info[[g]] <- list(pc=pc,v=v,k=k)
  }
  cols <- setdiff(names(a),y)
  mu <- sapply(a[cols],mean); sdv <- sapply(a[cols],sd)
  a[cols] <- scale(a[cols],center=mu,scale=sdv)
  b[cols] <- scale(b[cols],center=mu,scale=sdv)
  list(a=a,b=b,info=info)
}
z <- prepare(train,test)
variance <- do.call(rbind,lapply(names(z$info),function(g) data.frame(Group=g,PC=1:6,Variance=z$info[[g]]$v,Cumulative=cumsum(z$info[[g]]$v))))
kable(variance,digits=4)
```

| Group |  PC | Variance | Cumulative |
|:------|----:|---------:|-----------:|
| Bill  |   1 |   0.9086 |     0.9086 |
| Bill  |   2 |   0.0503 |     0.9589 |
| Bill  |   3 |   0.0178 |     0.9767 |
| Bill  |   4 |   0.0102 |     0.9869 |
| Bill  |   5 |   0.0067 |     0.9936 |
| Bill  |   6 |   0.0064 |     1.0000 |
| Pay   |   1 |   0.3354 |     0.3354 |
| Pay   |   2 |   0.1570 |     0.4923 |
| Pay   |   3 |   0.1417 |     0.6340 |
| Pay   |   4 |   0.1356 |     0.7696 |
| Pay   |   5 |   0.1211 |     0.8907 |
| Pay   |   6 |   0.1093 |     1.0000 |

``` r
ggplot(variance,aes(PC,Cumulative*100,color=Group))+geom_line()+geom_point()+geom_hline(yintercept=90,linetype=2)+theme_minimal()+labs(y='Cumulative variance (%)',title='Financial information retained')
```

![](credit-card-default_files/figure-gfm/s3-pca-1.png)<!-- -->

``` r
for(g in names(z$info)) print(kable(z$info[[g]]$pc$rotation[,seq_len(z$info[[g]]$k),drop=FALSE],digits=3))
```

    ## 
    ## 
    ## |          |    PC1|
    ## |:---------|------:|
    ## |BILL_AMT1 | -0.401|
    ## |BILL_AMT2 | -0.410|
    ## |BILL_AMT3 | -0.413|
    ## |BILL_AMT4 | -0.414|
    ## |BILL_AMT5 | -0.410|
    ## |BILL_AMT6 | -0.400|
    ## 
    ## 
    ## |         |    PC1|    PC2|    PC3|    PC4|    PC5|    PC6|
    ## |:--------|------:|------:|------:|------:|------:|------:|
    ## |PAY_AMT1 | -0.468|  0.339|  0.000| -0.232|  0.269|  0.734|
    ## |PAY_AMT2 | -0.455|  0.374| -0.125| -0.282|  0.326| -0.672|
    ## |PAY_AMT3 | -0.452|  0.137|  0.232| -0.042| -0.847| -0.055|
    ## |PAY_AMT4 | -0.395| -0.089|  0.371|  0.792|  0.262| -0.056|
    ## |PAY_AMT5 | -0.301| -0.770|  0.320| -0.438|  0.148| -0.029|
    ## |PAY_AMT6 | -0.350| -0.354| -0.831|  0.215| -0.112|  0.050|

### 4. Fit logistic models and random forest

The baseline and reduced logistic models use standardized predictors.
The forest uses the settings selected in Project 2.

``` r
base <- prepare(train,test,FALSE)
m0 <- glm(default.payment.next.month~.,data=base$a,family=binomial())
m3 <- glm(default.payment.next.month~.,data=z$a,family=binomial())
p0 <- predict(m0,base$b,type='response')
p3 <- predict(m3,z$b,type='response')
rftrain <- train; rftrain[[y]] <- factor(rftrain[[y]],levels=c(0,1))
set.seed(123)
rf <- randomForest(default.payment.next.month~.,data=rftrain,ntree=500,mtry=7,importance=TRUE)
pr <- predict(rf,test,type='prob')[,'1']
co <- coef(summary(m3))
kable(cbind(co,OddsRatio=exp(co[,1])),digits=4)
```

|             | Estimate | Std. Error |  z value | Pr(\>\|z\|) | OddsRatio |
|:------------|---------:|-----------:|---------:|------------:|----------:|
| (Intercept) |  -1.4625 |     0.0185 | -79.1225 |      0.0000 |    0.2317 |
| LIMIT_BAL   |  -0.0989 |     0.0225 |  -4.3979 |      0.0000 |    0.9058 |
| SEX         |  -0.0418 |     0.0168 |  -2.4903 |      0.0128 |    0.9591 |
| EDUCATION   |  -0.0784 |     0.0184 |  -4.2519 |      0.0000 |    0.9246 |
| MARRIAGE    |  -0.0849 |     0.0184 |  -4.6046 |      0.0000 |    0.9186 |
| AGE         |   0.0677 |     0.0183 |   3.7098 |      0.0002 |    1.0701 |
| PAY_0       |   0.6516 |     0.0222 |  29.2980 |      0.0000 |    1.9187 |
| PAY_2       |   0.0952 |     0.0269 |   3.5346 |      0.0004 |    1.0998 |
| PAY_3       |   0.0881 |     0.0303 |   2.9101 |      0.0036 |    1.0921 |
| PAY_4       |   0.0274 |     0.0328 |   0.8336 |      0.4045 |    1.0277 |
| PAY_5       |   0.0596 |     0.0339 |   1.7588 |      0.0786 |    1.0614 |
| PAY_6       |   0.0109 |     0.0281 |   0.3898 |      0.6967 |    1.0110 |
| Bill_PC1    |   0.0999 |     0.0229 |   4.3739 |      0.0000 |    1.1051 |
| Pay_PC1     |   0.3356 |     0.0419 |   8.0035 |      0.0000 |    1.3988 |
| Pay_PC2     |  -0.0751 |     0.0296 |  -2.5407 |      0.0111 |    0.9276 |
| Pay_PC3     |   0.0275 |     0.0246 |   1.1190 |      0.2631 |    1.0279 |
| Pay_PC4     |   0.0559 |     0.0271 |   2.0640 |      0.0390 |    1.0575 |
| Pay_PC5     |  -0.1009 |     0.0268 |  -3.7679 |      0.0002 |    0.9040 |
| Pay_PC6     |   0.0076 |     0.0365 |   0.2089 |      0.8345 |    1.0077 |

``` r
kable(AIC(m0,m3))
```

|     |  df |      AIC |
|:----|----:|---------:|
| m0  |  24 | 22331.57 |
| m3  |  19 | 22364.36 |

### 5. Select classification thresholds

Use five-fold training-only predictions for PCA logistic regression and
out-of-bag predictions for random forest. Refit PCA within each fold to
avoid leakage.

``` r
set.seed(123)
fold <- integer(nrow(train))
for(i in split(seq_len(nrow(train)),train[[y]])) fold[i] <- sample(rep(1:5,length.out=length(i)))
oof <- numeric(nrow(train))
for(k in 1:5) {
  f <- prepare(train[fold!=k,],train[fold==k,])
  fit <- glm(default.payment.next.month~.,data=f$a,family=binomial())
  oof[fold==k] <- predict(fit,f$b,type='response')
}
cutoff <- function(actual,prob) {
  r <- roc(actual,prob,levels=c(0,1),direction='<',quiet=TRUE)
  r$thresholds[which.max(r$sensitivities+r$specificities-1)]
}
c3 <- cutoff(train[[y]],oof)
cr <- cutoff(train[[y]],rf$votes[,'1'])
```

### 6. Evaluate predictive performance

Accuracy alone is insufficient because defaults are uncommon. Compare
recall, precision, specificity and ROC-AUC on the same test set.

``` r
metric <- function(name,p,c) {
  a <- test[[y]]; pred <- p>=c
  tp <- sum(pred & a==1); fp <- sum(pred & a==0)
  tn <- sum(!pred & a==0); fn <- sum(!pred & a==1)
  data.frame(Model=name,Threshold=c,Accuracy=(tp+tn)/length(a),Precision=tp/(tp+fp),Recall=tp/(tp+fn),Specificity=tn/(tn+fp),AUC=as.numeric(auc(roc(a,p,levels=c(0,1),direction='<',quiet=TRUE))),TP=tp,FN=fn,FP=fp,TN=tn)
}
results <- rbind(metric('Logistic',p0,.5),metric('Random forest',pr,.5),metric('PCA logistic',p3,.5),metric('Random forest tuned',pr,cr),metric('PCA logistic tuned',p3,c3))
kable(results,digits=4)
```

| Model | Threshold | Accuracy | Precision | Recall | Specificity | AUC | TP | FN | FP | TN |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic | 0.5000 | 0.8110 | 0.7146 | 0.2432 | 0.9724 | 0.7295 | 323 | 1005 | 129 | 4544 |
| Random forest | 0.5000 | 0.8209 | 0.6680 | 0.3788 | 0.9465 | 0.7706 | 503 | 825 | 250 | 4423 |
| PCA logistic | 0.5000 | 0.8107 | 0.7172 | 0.2387 | 0.9733 | 0.7295 | 317 | 1011 | 125 | 4548 |
| Random forest tuned | 0.2649 | 0.7517 | 0.4545 | 0.6099 | 0.7920 | 0.7706 | 810 | 518 | 972 | 3701 |
| PCA logistic tuned | 0.2584 | 0.7689 | 0.4805 | 0.5467 | 0.8320 | 0.7295 | 726 | 602 | 785 | 3888 |

``` r
curves <- lapply(list(Logistic=p0,`Random forest`=pr,`PCA logistic`=p3),function(p) roc(test[[y]],p,levels=c(0,1),direction='<',quiet=TRUE))
ggroc(curves,legacy.axes=TRUE)+geom_abline(slope=1,intercept=0,linetype=2)+theme_minimal()+labs(title='ROC comparison',x='False positive rate',y='True positive rate')
```

![](credit-card-default_files/figure-gfm/s3-evaluation-1.png)<!-- -->

# Stage 4: KNN and Decision Tree (Project 4)

## 1. Objective

Projects 1-3 fitted logistic regression, random forest and PCA +
logistic regression. This final stage adds two Module 12 classification
methods, **k-nearest neighbors (KNN)** and **decision trees (C5.0)**,
and compares all models on the same test set. Put `UCI_Credit_Card.csv`
in the same folder as this `.Rmd` before knitting.

``` r
# install.packages(c("C50","caret","pROC","randomForest","knitr","ggplot2"))
library(C50)
library(caret)
library(pROC)
library(randomForest)
library(knitr)
library(ggplot2)

set.seed(123)
d <- read.csv("UCI_Credit_Card.csv")
names(d)[names(d) == "default.payment.next.month"] <- "default"
d$ID <- NULL
stopifnot(!anyNA(d), all(d$default %in% c(0, 1)))

# Same stratified 80/20 split and seed as Projects 2 and 3, so the test set is identical
idx <- unlist(lapply(split(seq_len(nrow(d)), d$default),
                     function(i) sample(i, floor(.8 * length(i)))))
train <- d[idx, ]
test  <- d[-idx, ]
train$default <- factor(train$default, levels = c(0, 1), labels = c("No", "Yes"))
test$default  <- factor(test$default,  levels = c(0, 1), labels = c("No", "Yes"))
c(train = nrow(train), test = nrow(test))
```

    ## train  test 
    ## 23999  6001

``` r
prop.table(table(train$default)); prop.table(table(test$default))
```

    ## 
    ##        No       Yes 
    ## 0.7788241 0.2211759

    ## 
    ##        No       Yes 
    ## 0.7787035 0.2212965

## 2. Helper functions

All thresholds are chosen with training data only (a validation split
inside the training set). The test set is used once for the final
evaluation.

``` r
# Test-set metrics at a given threshold
metric <- function(name, prob, thr, actual = test$default) {
  pred <- prob >= thr
  tp <- sum(pred & actual == "Yes");  fp <- sum(pred & actual == "No")
  tn <- sum(!pred & actual == "No");  fn <- sum(!pred & actual == "Yes")
  auc_val <- as.numeric(auc(roc(actual, prob, levels = c("No", "Yes"),
                                direction = "<", quiet = TRUE)))
  data.frame(Model = name, Threshold = round(thr, 3),
             Accuracy = (tp + tn) / length(actual),
             Precision = ifelse(tp + fp > 0, tp / (tp + fp), NA),
             Recall = tp / (tp + fn), Specificity = tn / (tn + fp),
             AUC = auc_val, TP = tp, FN = fn, FP = fp, TN = tn)
}

# Youden threshold (sensitivity + specificity - 1) from training-only predictions
youden <- function(actual, prob) {
  r <- roc(actual, prob, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
  r$thresholds[which.max(r$sensitivities + r$specificities - 1)]
}

# Validation split INSIDE the training data (stratified 75/25)
set.seed(123)
vi <- unlist(lapply(split(seq_len(nrow(train)), train$default),
                    function(i) sample(i, floor(.25 * length(i)))))
subtrain <- train[-vi, ]
valid    <- train[vi, ]
```

## 3. Logistic regression and random forest (reference models)

These are refitted on the common split so the comparison is
like-for-like.

``` r
glm_fit  <- glm(default ~ ., data = train, family = binomial)
p_glm    <- predict(glm_fit, newdata = test, type = "response")

set.seed(123)
rf_fit   <- randomForest(default ~ ., data = train, ntree = 500, mtry = 7)
p_rf     <- predict(rf_fit, newdata = test, type = "prob")[, "Yes"]
thr_rf   <- youden(train$default, rf_fit$votes[, "Yes"])   # OOB-based threshold
```

## 4. Model 4: k-nearest neighbors

### 4.1 Prepare the predictors

KNN uses distances, so predictors must be numeric and on the same scale.
SEX, EDUCATION and MARRIAGE are dummy-coded; every column is then
centered and scaled using **training** means and standard deviations
only. A second feature set replaces the six correlated BILL_AMT
variables with their first principal component (fitted on training data,
as in Project 3).

``` r
cat_vars <- c("SEX", "EDUCATION", "MARRIAGE")
# Build dummy columns using levels seen in the full data (codes are fixed categories)
lv <- lapply(d[cat_vars], function(x) sort(unique(x)))
make_x <- function(df) {
  out <- df[, setdiff(names(df), c("default", cat_vars)), drop = FALSE]
  for (v in cat_vars) for (l in lv[[v]][-1]) out[[paste0(v, "_", l)]] <- as.numeric(df[[v]] == l)
  out
}
xtr <- make_x(train); xte <- make_x(test)
xsub <- make_x(subtrain); xval <- make_x(valid)

scale_with <- function(a, ...) {
  mu <- sapply(a, mean); sdv <- sapply(a, sd); sdv[sdv == 0] <- 1
  lapply(list(a, ...), function(z) as.data.frame(scale(z, center = mu, scale = sdv)))
}

# Feature set A: all predictors (scaled)
sA <- scale_with(xtr, xte);            A_tr <- sA[[1]]; A_te <- sA[[2]]
sA2 <- scale_with(xsub, xval);         A_sub <- sA2[[1]]; A_val <- sA2[[2]]

# Feature set B: bill amounts replaced by PC1 (PCA fitted on the training rows only)
bill <- paste0("BILL_AMT", 1:6)
pca_set <- function(fit_x, ...) {
  pc <- prcomp(fit_x[bill], center = TRUE, scale. = TRUE)
  conv <- function(z) { o <- z[, !names(z) %in% bill, drop = FALSE]
                        o$Bill_PC1 <- predict(pc, z[bill])[, 1]; o }
  c(list(conv(fit_x)), lapply(list(...), conv))
}
pB  <- pca_set(xtr, xte);   sB  <- scale_with(pB[[1]], pB[[2]])
B_tr <- sB[[1]]; B_te <- sB[[2]]
pB2 <- pca_set(xsub, xval); sB2 <- scale_with(pB2[[1]], pB2[[2]])
B_sub <- sB2[[1]]; B_val <- sB2[[2]]
c(features_A = ncol(A_tr), features_B = ncol(B_tr))
```

    ## features_A features_B 
    ##         30         25

### 4.2 Choose k on the validation split

``` r
k_grid <- c(11, 25, 51, 101, 201)
tune_knn <- function(Xs, Xv) {
  sapply(k_grid, function(k) {
    fit <- knn3(Xs, subtrain$default, k = k)
    p <- predict(fit, Xv, type = "prob")[, "Yes"]
    as.numeric(auc(roc(valid$default, p, levels = c("No", "Yes"),
                       direction = "<", quiet = TRUE)))
  })
}
tuneA <- tune_knn(A_sub, A_val)
tuneB <- tune_knn(B_sub, B_val)
kable(data.frame(k = k_grid, AUC_all_predictors = round(tuneA, 4),
                 AUC_with_bill_PC1 = round(tuneB, 4)),
      caption = "Validation AUC by k (training data only)")
```

|   k | AUC_all_predictors | AUC_with_bill_PC1 |
|----:|-------------------:|------------------:|
|  11 |             0.7236 |            0.7286 |
|  25 |             0.7353 |            0.7417 |
|  51 |             0.7405 |            0.7406 |
| 101 |             0.7437 |            0.7436 |
| 201 |             0.7407 |            0.7395 |

Validation AUC by k (training data only)

``` r
kA <- k_grid[which.max(tuneA)]; kB <- k_grid[which.max(tuneB)]
c(best_k_A = kA, best_k_B = kB)
```

    ## best_k_A best_k_B 
    ##      101      101

### 4.3 Final KNN models and thresholds

``` r
# Threshold: Youden on validation probabilities (model fitted on the sub-training rows)
thrA <- youden(valid$default, predict(knn3(A_sub, subtrain$default, k = kA), A_val, type = "prob")[, "Yes"])
thrB <- youden(valid$default, predict(knn3(B_sub, subtrain$default, k = kB), B_val, type = "prob")[, "Yes"])

# Refit on all training data and score the test set
p_knnA <- predict(knn3(A_tr, train$default, k = kA), A_te, type = "prob")[, "Yes"]
p_knnB <- predict(knn3(B_tr, train$default, k = kB), B_te, type = "prob")[, "Yes"]
c(thrA = thrA, thrB = thrB)
```

    ##      thrA      thrB 
    ## 0.1773442 0.1970491

## 5. Model 5: Decision tree (C5.0)

C5.0 uses information gain (entropy) to split. Trees need no scaling, so
the original predictors are used. Three versions are fitted: a single
tree, a boosted tree (10 trials) and a cost-sensitive tree in which
missing an actual default costs 3 times a false alarm.

``` r
xcols <- setdiff(names(train), "default")

tree1 <- C5.0(x = train[xcols], y = train$default)
tree_boost <- C5.0(x = train[xcols], y = train$default, trials = 10)

# Cost matrix: rows = predicted class, columns = true class
costs <- matrix(c(0, 1, 3, 0), nrow = 2, byrow = TRUE,
                dimnames = list(predicted = c("No", "Yes"), actual = c("No", "Yes")))
costs
```

    ##          actual
    ## predicted No Yes
    ##       No   0   1
    ##       Yes  3   0

``` r
tree_cost <- C5.0(x = train[xcols], y = train$default, costs = costs)

tree1                                  # tree size
```

    ## 
    ## Call:
    ## C5.0.default(x = train[xcols], y = train$default)
    ## 
    ## Classification Tree
    ## Number of samples: 23999 
    ## Number of predictors: 23 
    ## 
    ## Tree size: 6 
    ## 
    ## Non-standard options: attempt to group attributes

``` r
summary(tree1)                         # IF-THEN rules and training error
```

    ## 
    ## Call:
    ## C5.0.default(x = train[xcols], y = train$default)
    ## 
    ## 
    ## C5.0 [Release 2.07 GPL Edition]
    ## -------------------------------
    ## 
    ## Class specified by attribute `outcome'
    ## 
    ## Read 23999 cases (24 attributes) from undefined.data
    ## 
    ## Decision tree:
    ## 
    ## PAY_0 <= 1:
    ## :...PAY_2 <= 1: No (19700/2818)
    ## :   PAY_2 > 1:
    ## :   :...PAY_5 <= 0: No (1254/468)
    ## :       PAY_5 > 0: Yes (541/258)
    ## PAY_0 > 1:
    ## :...PAY_2 > -1: Yes (2402/702)
    ##     PAY_2 <= -1:
    ##     :...PAY_3 <= -1: No (71/17)
    ##         PAY_3 > -1: Yes (31/9)
    ## 
    ## 
    ## Evaluation on training data (23999 cases):
    ## 
    ##      Decision Tree   
    ##    ----------------  
    ##    Size      Errors  
    ## 
    ##       6 4272(17.8%)   <<
    ## 
    ## 
    ##     (a)   (b)    <-classified as
    ##    ----  ----
    ##   17722   969    (a): class No
    ##    3303  2005    (b): class Yes
    ## 
    ## 
    ##  Attribute usage:
    ## 
    ##  100.00% PAY_0
    ##  100.00% PAY_2
    ##    7.48% PAY_5
    ##    0.43% PAY_3

``` r
kable(C5imp(tree1, metric = "usage"), caption = "Predictor usage in the single tree (%)")
```

|           | Overall |
|:----------|--------:|
| PAY_0     |  100.00 |
| PAY_2     |  100.00 |
| PAY_5     |    7.48 |
| PAY_3     |    0.43 |
| LIMIT_BAL |    0.00 |
| SEX       |    0.00 |
| EDUCATION |    0.00 |
| MARRIAGE  |    0.00 |
| AGE       |    0.00 |
| PAY_4     |    0.00 |
| PAY_6     |    0.00 |
| BILL_AMT1 |    0.00 |
| BILL_AMT2 |    0.00 |
| BILL_AMT3 |    0.00 |
| BILL_AMT4 |    0.00 |
| BILL_AMT5 |    0.00 |
| BILL_AMT6 |    0.00 |
| PAY_AMT1  |    0.00 |
| PAY_AMT2  |    0.00 |
| PAY_AMT3  |    0.00 |
| PAY_AMT4  |    0.00 |
| PAY_AMT5  |    0.00 |
| PAY_AMT6  |    0.00 |

Predictor usage in the single tree (%)

``` r
p_tree  <- predict(tree1, test[xcols], type = "prob")[, "Yes"]
p_boost <- predict(tree_boost, test[xcols], type = "prob")[, "Yes"]
cls_cost <- predict(tree_cost, test[xcols], type = "class")

# Threshold for the boosted tree: Youden on validation data (fitted on sub-training rows)
tb_sub <- C5.0(x = subtrain[xcols], y = subtrain$default, trials = 10)
thr_boost <- youden(valid$default, predict(tb_sub, valid[xcols], type = "prob")[, "Yes"])
t1_sub <- C5.0(x = subtrain[xcols], y = subtrain$default)
thr_tree <- youden(valid$default, predict(t1_sub, valid[xcols], type = "prob")[, "Yes"])
c(thr_tree = thr_tree, thr_boost = thr_boost)
```

    ##  thr_tree thr_boost 
    ## 0.1960304 0.1467639

## 6. Test-set comparison of all models

``` r
cost_row <- {
  tp <- sum(cls_cost == "Yes" & test$default == "Yes"); fn <- sum(cls_cost == "No" & test$default == "Yes")
  fp <- sum(cls_cost == "Yes" & test$default == "No");  tn <- sum(cls_cost == "No" & test$default == "No")
  data.frame(Model = "C5.0 cost-sensitive (3:1)", Threshold = NA,
             Accuracy = (tp + tn) / nrow(test), Precision = tp / (tp + fp),
             Recall = tp / (tp + fn), Specificity = tn / (tn + fp), AUC = NA,
             TP = tp, FN = fn, FP = fp, TN = tn)
}

results <- rbind(
  metric("Logistic (0.50)", p_glm, .5),
  metric("Random forest (0.50)", p_rf, .5),
  metric("Random forest (tuned)", p_rf, thr_rf),
  metric("KNN, all predictors (0.50)", p_knnA, .5),
  metric("KNN, all predictors (tuned)", p_knnA, thrA),
  metric("KNN, bill PC1 (tuned)", p_knnB, thrB),
  metric("C5.0 tree (0.50)", p_tree, .5),
  metric("C5.0 tree (tuned)", p_tree, thr_tree),
  metric("C5.0 boosted (0.50)", p_boost, .5),
  metric("C5.0 boosted (tuned)", p_boost, thr_boost),
  cost_row)
kable(results, digits = 4, caption = "Test-set performance, common test set")
```

| Model | Threshold | Accuracy | Precision | Recall | Specificity | AUC | TP | FN | FP | TN |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic (0.50) | 0.500 | 0.8110 | 0.7146 | 0.2432 | 0.9724 | 0.7295 | 323 | 1005 | 129 | 4544 |
| Random forest (0.50) | 0.500 | 0.8202 | 0.6667 | 0.3750 | 0.9467 | 0.7707 | 498 | 830 | 249 | 4424 |
| Random forest (tuned) | 0.270 | 0.7565 | 0.4617 | 0.6032 | 0.8001 | 0.7707 | 801 | 527 | 934 | 3739 |
| KNN, all predictors (0.50) | 0.500 | 0.8047 | 0.6560 | 0.2470 | 0.9632 | 0.7518 | 328 | 1000 | 172 | 4501 |
| KNN, all predictors (tuned) | 0.177 | 0.6917 | 0.3850 | 0.6581 | 0.7013 | 0.7518 | 874 | 454 | 1396 | 3277 |
| KNN, bill PC1 (tuned) | 0.197 | 0.7367 | 0.4320 | 0.6024 | 0.7749 | 0.7557 | 800 | 528 | 1052 | 3621 |
| C5.0 tree (0.50) | 0.500 | 0.8197 | 0.6640 | 0.3750 | 0.9461 | 0.6948 | 498 | 830 | 252 | 4421 |
| C5.0 tree (tuned) | 0.196 | 0.8057 | 0.5735 | 0.4759 | 0.8994 | 0.6948 | 632 | 696 | 470 | 4203 |
| C5.0 boosted (0.50) | 0.500 | 0.8147 | 0.6227 | 0.4127 | 0.9290 | 0.7578 | 548 | 780 | 332 | 4341 |
| C5.0 boosted (tuned) | 0.147 | 0.7627 | 0.4712 | 0.5904 | 0.8117 | 0.7578 | 784 | 544 | 880 | 3793 |
| C5.0 cost-sensitive (3:1) | NA | 0.7992 | 0.7617 | 0.1348 | 0.9880 | NA | 179 | 1149 | 56 | 4617 |

Test-set performance, common test set

``` r
curves <- list(Logistic = p_glm, `Random forest` = p_rf, KNN = p_knnA, `C5.0 boosted` = p_boost)
curves <- lapply(curves, function(p) roc(test$default, p, levels = c("No", "Yes"), direction = "<", quiet = TRUE))
ggroc(curves, legacy.axes = TRUE) + geom_abline(slope = 1, intercept = 0, linetype = 2) +
  theme_minimal() + labs(title = "Test-set ROC comparison", x = "False positive rate", y = "True positive rate")
```

![](credit-card-default_files/figure-gfm/s4-compare-1.png)<!-- -->

``` r
# Is the random forest AUC significantly different from KNN and the boosted tree?
roc.test(curves[["Random forest"]], curves[["KNN"]], method = "delong")
```

    ## 
    ##  DeLong's test for two correlated ROC curves
    ## 
    ## data:  curves[["Random forest"]] and curves[["KNN"]]
    ## Z = 3.0171, p-value = 0.002552
    ## alternative hypothesis: true difference in AUC is not equal to 0
    ## 95 percent confidence interval:
    ##  0.006635131 0.031238329
    ## sample estimates:
    ## AUC of roc1 AUC of roc2 
    ##   0.7706900   0.7517533

``` r
roc.test(curves[["Random forest"]], curves[["C5.0 boosted"]], method = "delong")
```

    ## 
    ##  DeLong's test for two correlated ROC curves
    ## 
    ## data:  curves[["Random forest"]] and curves[["C5.0 boosted"]]
    ## Z = 2.4586, p-value = 0.01395
    ## alternative hypothesis: true difference in AUC is not equal to 0
    ## 95 percent confidence interval:
    ##  0.002620823 0.023224748
    ## sample estimates:
    ## AUC of roc1 AUC of roc2 
    ##   0.7706900   0.7577672

## 7. Discussion notes

- Compare AUC first: it does not depend on the threshold. Then compare
  recall and precision at the tuned thresholds, since only about 22% of
  clients default.
- KNN: report the chosen k, and whether replacing the six bill amounts
  with PC1 changed performance.
- Decision tree: report tree size, the first split (expected PAY_0) and
  whether boosting improved AUC.
- Cost-sensitive tree: it raises recall by accepting more false
  positives; the 3:1 cost is an assumption, not an estimated business
  cost.
- Limitations: one split; thresholds from a single validation split;
  historical data from Taiwan (2005); results are predictive, not
  causal.

# Disclosure

I used ChatGPT to help inspect the dataset, framing idea, develop and
explain the R code, draft the report, and correcting grammar.
