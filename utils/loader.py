import pandas as pd
import numpy as np
import os

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing file: {path}")
    df = pd.read_csv(path)
    print(f"loaded: {path} ({df.shape[0]} rows)")
    return df

def clean_data(df):
    df = df.copy()
    numeric_cols = df.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.drop_duplicates()
    return df

def load_and_clean(path):
    return clean_data(load_data(path))