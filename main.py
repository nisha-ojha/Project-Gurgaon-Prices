import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

#1. Load the dataset
housing = pd.read_csv("housing.csv")


#2. Create a Stratified Test Set
housing['income_cat'] = pd.cut(housing["median_income"],
                               bins = [0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
                               labels = [1,2,3,4,5])
split = StratifiedShuffleSplit (n_splits = 1, test_size = 0.2, random_state = 42)

for train_index, test_index in split.split(housing, housing['income_cat']):
    strat_train_set = housing.iloc[train_index].drop("income_cat", axis=1)
    strat_test_set = housing.iloc[test_index].drop("income_cat", axis=1)

#We will work on the copy of the trainig data
housing = strat_train_set.copy()

#3. Separrate features and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value",axis = 1)

print(housing, housing_labels)

#4. Separate Numberical and Categorical Columns

num_attribs = housing.drop("ocean_proximity", axis = 1).columns.tolist()
cat_attribs = ["ocean_proximity"]

#5.(a) Let's make the pipeline for numerical
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

#5.(b) Let's make the pipeline for categorical
cat_pipeline = Pipeline([
    # ("ordinal", OrdinalEncoder())  # Use this if you prefer ordinal encoding
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
# (c)Full pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs),
])
# 6. Transform the data
housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared.shape)
# housing_prepared is now a NumPy array ready for training
print(housing_prepared.shape)

