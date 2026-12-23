import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DROP_COLS = ["instant", "dteday", "casual", "registered", "atemp"]
CATEGORICAL_COLS = ["season", "weathersit", "weekday", "mnth"]
CATEGORIES = {
    "season": [1, 2, 3, 4],
    "weathersit": [1, 2, 3],
    "weekday": list(range(7)),
    "mnth": list(range(1, 13)),
}
TARGET = "cnt"
FEATURE_COLS = ["yr", "holiday", "workingday", "temp", "hum", "windspeed"]
FEATURE_COLS += [
    f"{col}_{value}"
    for col, values in CATEGORIES.items()
    for value in values[1:]
]
REQUIRED = set(DROP_COLS + CATEGORICAL_COLS + FEATURE_COLS[:6] + [TARGET])


def load_data(path):
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[list(REQUIRED)].isna().any().any():
        raise ValueError("Missing values found")
    dates = pd.to_datetime(df["dteday"], errors="raise")
    if dates.duplicated().any() or df.duplicated().any():
        raise ValueError("Duplicate observations or dates found")
    if not (df["casual"] + df["registered"] == df[TARGET]).all():
        raise ValueError("Target consistency check failed")
    if (df[TARGET] < 0).any():
        raise ValueError("Negative rental counts")
    return df


def encode(df):
    df = df.drop(columns=DROP_COLS).copy()
    for col, categories in CATEGORIES.items():
        if not df[col].isin(categories).all():
            raise ValueError(f"Unexpected category in {col}")
        df[col] = pd.Categorical(df[col], categories=categories)

    df = pd.get_dummies(
        df, columns=CATEGORICAL_COLS, drop_first=True, dtype=int
    )
    return df[FEATURE_COLS], df[TARGET]


def load_and_clean(path):
    return encode(load_data(path))


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)


def save_split(split, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in zip(
        ["X_train", "X_test", "y_train", "y_test"], split
    ):
        data.to_csv(output_dir / f"{name}.csv", index=False)
    print(f"Saved: {output_dir}")
    print(f"Train: {split[0].shape}, Test: {split[1].shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data/raw/day.csv"
    )
    parser.add_argument(
        "--split", choices=["random", "chronological"], default="random"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    df = load_data(args.input)

    if args.split == "chronological":
        df = df.sort_values("dteday").reset_index(drop=True)
        X, y = encode(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        output = args.output or ROOT / "data/processed_chronological"
        if output.resolve() == (ROOT / "data/processed").resolve():
            parser.error("Chronological data must not overwrite baseline data")
        save_split((X_train, X_test, y_train, y_test), output)
        dates = pd.to_datetime(df["dteday"])
        pd.DataFrame({"dteday": dates.iloc[:len(X_train)]}).to_csv(
            output / "dates_train.csv", index=False
        )
        pd.DataFrame({"dteday": dates.iloc[len(X_train):]}).to_csv(
            output / "dates_test.csv", index=False
        )
        print(f"Last train date: {dates.iloc[len(X_train)-1].date()}")
        print(f"First test date: {dates.iloc[len(X_train)].date()}")
    else:
        output = args.output or ROOT / "data/processed"
        save_split(split_data(*encode(df)), output)


if __name__ == "__main__":
    main()
