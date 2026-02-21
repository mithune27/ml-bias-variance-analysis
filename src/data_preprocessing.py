# src/data_preprocessing.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(filepath):

    df = pd.read_csv(filepath)

    # Handle missing values
    df.replace(" ?", np.nan, inplace=True)
    df.dropna(inplace=True)

    # Convert target
    df["income"] = df["income"].apply(lambda x: 1 if ">50K" in x else 0)

    # One-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop("income", axis=1)
    y = df["income"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    return X_train, X_test, y_train, y_test, X.columns