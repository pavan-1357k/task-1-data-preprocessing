# Task 1: Data Cleaning & Preprocessing

AI & ML Internship. Cleaning the Titanic dataset to make it ready for ML.

## Run
```bash
pip install -r requirements.txt
python preprocessing.py
```

## Steps
1. **Explore:** 891 rows, 12 columns. Missing: Age 177, Cabin 687, Embarked 2.
2. **Missing values:** Age filled with the median per class and sex, Embarked with the mode. Cabin (~77% missing) replaced by a `HasCabin` flag. Dropped PassengerId, Name, Ticket.
3. **Outliers:** boxplots and the 1.5×IQR rule on Age and Fare; 140 rows removed.
4. **Encoding:** Sex mapped to 0/1, Embarked one-hot encoded.
5. **Scaling:** Age and Fare standardized.

Result: 751 rows, 10 columns, no missing values (`data/titanic_cleaned.csv`). The console log is in `output.txt`.

**Limitations:** removed rows survived more often (59.3%) than kept rows (34.5%), so outlier removal can bias a model. For modelling, split train/test first and fit the imputer, IQR limits and scaler on the training set only.

## Plots
![Missing values](images/missing_values.png)
![Before](images/boxplots_before.png)
![After](images/boxplots_after.png)

## Interview Questions
1. **Types of missing data:** MCAR (missing completely at random), MAR (depends on other observed columns), MNAR (depends on the missing value itself).
2. **Categorical variables:** encode them as numbers: one-hot, label/ordinal, or frequency/target encoding for many categories.
3. **Normalization vs standardization:** normalization rescales to a fixed range, usually 0 to 1. Standardization gives mean 0 and standard deviation 1.
4. **Detecting outliers:** boxplots/IQR, z-score, scatter plots, Isolation Forest.
5. **Why preprocessing matters:** most models need complete numeric input, and noisy or badly scaled data hurts learning.
6. **One-hot vs label encoding:** one-hot makes a binary column per category (no order implied). Label encoding gives each category an integer, which suits ordered data or tree models.
7. **Data imbalance:** class weights, oversampling (SMOTE), undersampling, and metrics such as F1 or PR-AUC instead of accuracy.
8. **Can preprocessing affect accuracy?** Yes. Imputation, encoding, scaling and outlier handling can raise or lower it.
