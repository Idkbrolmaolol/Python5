import pandas as pd

train = pd.DataFrame({
    "age": [25, None, 40, 33],
    "city": ["NY", "SF", None, "NY"],
})

test = pd.DataFrame({
    "age": [None, 50],
    "city": ["SF", None],
})

def fit_imputer(train_df, num_cols, cat_cols):
    params = {"num": {}, "cat": {}}
    for col in num_cols:
        params["num"][col] = train_df[col].median()
    for col in cat_cols:
        params["cat"][col] = train_df[col].mode()[0]
    return params

def transform_imputer(df, params, add_indicators=True):
    df = df.copy()

    for col, value in params["num"].items():
        if add_indicators:
            df[col + "_missing"] = df[col].isna().astype(int)
        df[col] = df[col].fillna(value)

    for col, value in params["cat"].items():
        if add_indicators:
            df[col + "_missing"] = df[col].isna().astype(int)
        df[col] = df[col].fillna(value)

    return df

num_cols = ["age"]
cat_cols = ["city"]

params = fit_imputer(train, num_cols, cat_cols)

train_no_ind = transform_imputer(train, params, add_indicators=False)
train_with_ind = transform_imputer(train, params, add_indicators=True)

test_no_ind = transform_imputer(test, params, add_indicators=False)
test_with_ind = transform_imputer(test, params, add_indicators=True)