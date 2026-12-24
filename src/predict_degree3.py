import pandas as pd
import numpy as np
import joblib
import sklearn

def predict_demand(pipeline, fields):
    """Return daily rentals from a single UI record."""
    names = list(pipeline.feature_names_in_)
    groups = dict(season=range(1, 5), weathersit=range(1, 4),
                  weekday=range(7), mnth=range(1, 13))
    base = ['yr', 'holiday', 'workingday', 'temp', 'hum', 'windspeed']
    row = dict(fields)
    if set(row) == set(base + list(groups)):
        for key, levels in groups.items():
            value = float(row.pop(key))
            if value not in levels:
                raise ValueError(key)
            for level in levels[1:]:
                row[f'{key}_{level}'] = int(value == level)
    if set(row) != set(names):
        raise ValueError(f'Missing: {set(names)-set(row)}, extra: {set(row)-set(names)}')
    X = pd.DataFrame([row], columns=names).astype(float)
    if not np.isfinite(X.values).all() or not X.iloc[0].between(0, 1).all():
        raise ValueError("Expected finite normalized inputs in [0, 1]")
    if not X.drop(columns=['temp','hum','windspeed']).isin([0,1]).all().all():
        raise ValueError("Expected binary flags")
    for key in groups:
        if X.filter(regex=f'^{key}_').values.sum() > 1:
            raise ValueError(key)
    return float(pipeline.predict(X)[0])

