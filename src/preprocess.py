import os
import pandas as pd
from sklearn.model_selection import train_test_split

DROP_COLS = ["instant", "dteday", "casual", "registered", "atemp"]
CATEGORICAL_COLS = ["season", "weathersit", "weekday", "mnth"]
TARGET = "cnt"


def load_and_clean(path):
    """Բեռնում է day.csv-ը, հեռացնում leakage և ID սյուները, կատարում One-Hot Encoding։"""
    df = pd.read_csv(path)

    # Հեռացնում ենք leakage, ID և կրկնվող սյուները
    df = df.drop(columns=DROP_COLS)

    # One-Hot Encoding կատեգորիական սյուների համար
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True, dtype=int)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def split_data(X, y):
    """Բաժանում է train/test՝ 80/20 հարաբերությամբ։"""
    return train_test_split(X, y, test_size=0.2, random_state=42)






DROP_COLS = ["instant", "dteday", "casual", "registered", "atemp"]
CATEGORICAL_COLS = ["season", "weathersit", "weekday", "mnth"]
TARGET = "cnt"


def load_and_clean(path):
    """Բեռնում է day.csv-ը, հեռացնում leakage և ID սյուները, կատարում One-Hot Encoding։"""
    df = pd.read_csv(path)
    df = df.drop(columns=DROP_COLS)
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True, dtype=int)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def split_data(X, y):
    """Բաժանում է train/test՝ 80/20, random_state=42։"""
    return train_test_split(X, y, test_size=0.2, random_state=42)


if __name__ == "__main__":
    X, y = load_and_clean("data/raw/day.csv")
    X_train, X_test, y_train, y_test = split_data(X, y)

    os.makedirs("data/processed", exist_ok=True)
    X_train.to_csv("data/processed/X_train.csv", index=False)
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)

    print("X:", X.shape)
    print("X_train:", X_train.shape, "X_test:", X_test.shape)
    print("Պահպանված է data/processed/-ում")
