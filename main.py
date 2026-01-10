import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------
MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"
TRAIN_FILE = "housing.csv"
INPUT_FILE = "input.csv"
OUTPUT_FILE = "output.csv"


# --------------------------------------------------
# PIPELINE BUILDER
# --------------------------------------------------
def build_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline


# --------------------------------------------------
# TRAIN MODEL (ONLY IF NOT SAVED)
# --------------------------------------------------
if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):

    print("🔹 Training model...")

    # 1. Load training data
    housing = pd.read_csv(TRAIN_FILE)

    # 2. Stratified split
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    split = StratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=42
    )

    for train_index, test_index in split.split(housing, housing["income_cat"]):
        strat_train_set = housing.iloc[train_index].drop("income_cat", axis=1)

    housing = strat_train_set.copy()

    # 3. Separate features & labels
    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)

    # 4. Attribute lists
    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    # 5. Build & apply pipeline
    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)

    # 6. Train model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(housing_prepared, housing_labels)

    # 7. Save model & pipeline
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("✅ Model trained and saved successfully!")


# --------------------------------------------------
# LOAD MODEL & RUN INFERENCE
# --------------------------------------------------
else:
    print("🔹 Loading trained model...")

    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    if not os.path.exists(INPUT_FILE):
        print("⚠️ input.csv not found.")
        print("➡️ Please add input.csv to run inference.")
    else:
        input_data = pd.read_csv(INPUT_FILE)

        transformed_input = pipeline.transform(input_data)
        predictions = model.predict(transformed_input)

        input_data["median_house_value"] = predictions
        input_data.to_csv(OUTPUT_FILE, index=False)

        print("✅ Inference complete.")
        print(f"📄 Results saved to {OUTPUT_FILE}")
