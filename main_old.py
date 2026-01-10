import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error


# 1. Load the dataset
housing = pd.read_csv("housing.csv")

# 2. Create a Stratified Train-Test Split
housing["income_cat"] = pd.cut(
    housing["median_income"],
    bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5]
)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_set = housing.iloc[train_index].drop("income_cat", axis=1)
    strat_test_set = housing.iloc[test_index].drop("income_cat", axis=1)

# Work on training set copy
housing = strat_train_set.copy()

# 3. Separate features and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

# 4. Separate numerical and categorical attributes
num_attribs = housing.drop("ocean_proximity", axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

# 5. Numerical pipeline
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 6. Categorical pipeline
cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Full preprocessing pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs)
])

# 8. Prepare the data
housing_prepared = full_pipeline.fit_transform(housing)

# --------------------------------------------------
# MODEL TRAINING & EVALUATION
# --------------------------------------------------

# 🔹 Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)

lin_preds = lin_reg.predict(housing_prepared)
lin_rmse = root_mean_squared_error(housing_labels, lin_preds)
print("Linear Regression RMSE:", lin_rmse)

# 🔹 Decision Tree (Cross-Validation)
tree_reg = DecisionTreeRegressor(random_state=42)

tree_rmse_scores = cross_val_score(
    tree_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)

tree_rmse_scores = -tree_rmse_scores  # convert to positive
print("Decision Tree RMSE:")
print(pd.Series(tree_rmse_scores).describe())

# 🔹 Random Forest
forest_reg = RandomForestRegressor(random_state=42)
forest_reg.fit(housing_prepared, housing_labels)

forest_preds = forest_reg.predict(housing_prepared)
forest_rmse = root_mean_squared_error(housing_labels, forest_preds)
print("Random Forest RMSE:", forest_rmse)
