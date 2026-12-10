"""Task 1: Data cleaning and preprocessing on the Titanic dataset."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

NUMERIC = ["Age", "Fare"]


def boxplots(df, path, title):
    fig, axes = plt.subplots(1, len(NUMERIC), figsize=(10, 4))
    for ax, col in zip(axes, NUMERIC):
        sns.boxplot(y=df[col], ax=ax)
        ax.set_title(col)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# 1. Import and explore
df = pd.read_csv("data/titanic.csv")
print("Shape:", df.shape)
df.info()
print("\nMissing values:\n", df.isnull().sum())
print("\nSummary:\n", df.describe())

plt.figure(figsize=(9, 5))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False)
plt.title("Missing values")
plt.tight_layout()
plt.savefig("images/missing_values.png", dpi=120)
plt.close()

# 2. Handle missing values
df["Age"] = df["Age"].fillna(df.groupby(["Pclass", "Sex"])["Age"].transform("median"))
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["HasCabin"] = df["Cabin"].notna().astype(int)  # Cabin is ~77% missing
df = df.drop(columns=["Cabin", "PassengerId", "Name", "Ticket"])

# 3. Visualize and remove outliers (IQR rule), before scaling
boxplots(df, "images/boxplots_before.png", "Before outlier removal")
q1, q3 = df[NUMERIC].quantile(0.25), df[NUMERIC].quantile(0.75)
iqr = q3 - q1
outlier = ((df[NUMERIC] < q1 - 1.5 * iqr) | (df[NUMERIC] > q3 + 1.5 * iqr)).any(axis=1)
print(f"\nRemoving {outlier.sum()} outlier rows of {len(df)}")
print("Survival rate, removed rows:", round(df.loc[outlier, "Survived"].mean(), 3))
print("Survival rate, kept rows:", round(df.loc[~outlier, "Survived"].mean(), 3))
df = df[~outlier].reset_index(drop=True)
boxplots(df, "images/boxplots_after.png", "After outlier removal")

# 4. Encode categorical features
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)

# 5. Standardize numerical features
df[NUMERIC] = StandardScaler().fit_transform(df[NUMERIC])

assert df.isnull().sum().sum() == 0
assert all(np.issubdtype(t, np.number) for t in df.dtypes)
df.to_csv("data/titanic_cleaned.csv", index=False)
print("\nFinal shape:", df.shape)
print(df.head())
