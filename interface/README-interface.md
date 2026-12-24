# Bike Sharing Demand — prediction interface

Copy this entire `interface/` directory into the repository root, alongside the existing `src/` and `models/` folders.

From the existing repository and activated virtual environment:

```bash
python -m pip install -r interface/requirements.txt
python interface/app.py
```

Open **http://127.0.0.1:8000** in a browser. If port 8000 is occupied, run `python interface/app.py --port 8001`.

Use the **EN / ՀԱՅ** buttons in the header to switch languages without resetting inputs or results.

The local Python HTTP server calls the team's unmodified `src/predict_degree3.py` with `models/linear_poly_degree3.joblib`, trained with scikit-learn 1.8.0. There is no retraining or fabricated result.

## Inputs

The calendar uses 2011–2012 year codes, translated month names, seasons (1 winter, 2 spring, 3 summer, 4 autumn), Sunday=0, holiday and working-day flags. Weather categories are 1–3. The UI converts temperature in °C via (temp + 8) / 47, humidity in % via hum / 100, and wind speed in m/s via (windspeed × 3.6) / 67. The API still accepts only normalized values. The temperature conversion follows the updated UCI scaling of the underlying hourly observations; the older dataset documentation used a different temperature scale. Wind speed assumes the commonly used km/h interpretation. These units are for demonstration of the historical model, not a live forecast. Source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset Working day is derived from the selected weekday and holiday. The quick weather buttons only change the relevant weather field (temperature for Warm day, weather category for Rainy day and Sunny day); other inputs and the calendar filter are preserved.

## Validation

```bash
python -m unittest discover -s interface -p 'test_*.py' -v
```

The tests use the supplied model and prediction function. The existing evaluation metrics are for the historical randomly split test set and are not an independent estimate of future performance. A negative raw model prediction is displayed as 0 rentals, accompanied by an explicit warning; the original trained model and evaluation metrics are unchanged. Month/season validation uses simplified calendar seasons (December–February winter, March–May spring, June–August summer, September–November autumn). Dataset season boundaries may not match these month-level groups exactly. Selecting a season filters months; Show all months lets users choose any month and automatically updates the season.

Only load the trusted team model; joblib is a pickle-based format. No live weather API, internet connection, or extra web framework is required once Python dependencies are installed.
