import unittest
from app import predict, validate, get_predictor, presentation_prediction, SEASON_MONTHS

BASE = dict(yr=1, mnth=5, season=2, weekday=3, holiday=0, workingday=1,
            weathersit=1, temp=.6, hum=.5, windspeed=.2)

class InterfaceTests(unittest.TestCase):
    def test_model_loaded(self):
        self.assertTrue(callable(get_predictor()))

    def test_actual_prediction(self):
        self.assertAlmostEqual(predict(BASE), 7104.583031733891, places=5)

    def test_weather_changes_prediction(self):
        self.assertNotEqual(predict(BASE), predict({**BASE, "weathersit": 3}))

    def test_month_season_mapping(self):
        for season, months in SEASON_MONTHS.items():
            for month in range(1, 13):
                with self.subTest(season=season, month=month):
                    data = {**BASE, "season": season, "mnth": month}
                    if month in months:
                        self.assertEqual(validate(data)["mnth"], month)
                    else:
                        with self.assertRaisesRegex(ValueError, "Month and season"):
                            validate(data)

    def test_nonnegative_display(self):
        self.assertEqual(presentation_prediction(-400), {"prediction": 0, "clipped": True})
        self.assertEqual(presentation_prediction(0), {"prediction": 0, "clipped": False})
        self.assertEqual(presentation_prediction(4500), {"prediction": 4500, "clipped": False})

    def test_invalid_inputs(self):
        for changes in ({"temp": 1.1}, {"weathersit": 4}, {"yr": True},
                        {"mnth": 2.5}, {"hum": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate({**BASE, **changes})

if __name__ == "__main__":
    unittest.main()
