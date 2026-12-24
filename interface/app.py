from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import math
import argparse
import sys
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
FIELDS = {
    "season": (1, 4), "yr": (0, 1), "mnth": (1, 12),
    "holiday": (0, 1), "weekday": (0, 6), "workingday": (0, 1),
    "weathersit": (1, 3), "temp": (0, 1), "hum": (0, 1),
    "windspeed": (0, 1),
}
CONTINUOUS = {"temp", "hum", "windspeed"}
SEASON_MONTHS = {1: (12, 1, 2), 2: (3, 4, 5), 3: (6, 7, 8), 4: (9, 10, 11)}


def validate(data):
    if not isinstance(data, dict) or set(data) != set(FIELDS):
        raise ValueError("Please complete all input fields.")
    result = {}
    for key, (low, high) in FIELDS.items():
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError(f"Invalid value: {key}")
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Value out of range: {key}")
        if key not in CONTINUOUS and value != int(value):
            raise ValueError(f"Invalid category: {key}")
        result[key] = float(value) if key in CONTINUOUS else int(value)
    if result["mnth"] not in SEASON_MONTHS[result["season"]]:
        raise ValueError("Month and season must match.")
    return result

@lru_cache(maxsize=1)
def get_predictor():
    import joblib
    import sklearn

    if sklearn.__version__ != "1.8.0":
        raise RuntimeError("Install scikit-learn==1.8.0 before starting the app.")
    model_path = ROOT / "models" / "linear_poly_degree3.joblib"
    if not model_path.is_file():
        raise FileNotFoundError("Missing models/linear_poly_degree3.joblib")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.predict_degree3 import predict_demand

    # This is the team's existing trained model, not a newly trained model.
    model = joblib.load(model_path)
    degree = model["preprocessor"].named_transformers_["temp_poly"]["poly"].degree
    if degree != 3 or len(model.feature_names_in_) != 28:
        raise RuntimeError("Expected the team's trained Degree 3 pipeline.")
    return lambda data: predict_demand(model, data)

def predict(data):
    result = float(get_predictor()(validate(data)))
    if not math.isfinite(result):
        raise RuntimeError("The model returned an invalid prediction.")
    return result

def presentation_prediction(raw_prediction):
    """Keep the trained model's output internally; display nonnegative counts."""
    return {"prediction": max(0.0, raw_prediction), "clipped": raw_prediction < 0}

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            try:
                get_predictor()
                self.reply(200, {"ready": True, "message": "Model connected"})
            except Exception as exc:
                self.reply(200, {"ready": False, "message": str(exc)})
            return
        files = {"/": ("index.html", "text/html; charset=utf-8"),
                 "/style.css": ("style.css", "text/css; charset=utf-8"),
                 "/app.js": ("app.js", "text/javascript; charset=utf-8")}
        if self.path not in files:
            self.send_error(404)
            return
        name, mimetype = files[self.path]
        body = (STATIC / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request.")
            data = validate(json.loads(self.rfile.read(length)))
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.reply(400, {"error": str(exc)})
            return
        try:
            self.reply(200, presentation_prediction(predict(data)))
        except Exception as exc:
            self.reply(503, {"error": str(exc)})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bike Sharing Demand interface")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Bike Demand interface: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
