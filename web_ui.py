"""A small browser UI for trying the saved crop yield model locally."""
from __future__ import annotations

from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

import pandas as pd

import test_inference as inference


def get_model():
    meta = inference.load_metadata(inference.METADATA_FILE)
    inference.check_versions(meta)
    feature_function, engineered = inference.import_feature_function()
    pipeline = inference.load_pipeline(inference.PIPELINE_FILE, meta)
    schema = inference.resolve_schema(meta, pipeline, engineered)
    return meta, feature_function, engineered, pipeline, schema


META, FEATURE_FUNCTION, ENGINEERED, PIPELINE, SCHEMA = get_model()


def page(message: str = "") -> str:
    controls = []
    for col in SCHEMA["input_features"]:
        label = escape(col.replace("_", " "))
        if col in SCHEMA["numeric_inputs"]:
            bounds = META.get("inputs_required", {}).get(col, {})
            min_attr = f' min="{bounds["min"]}"' if bounds.get("min") is not None else ""
            max_attr = f' max="{bounds["max"]}"' if bounds.get("max") is not None else ""
            step = "1" if col in ("Fertilizer_Used", "Irrigation_Used") else "any"
            control = f'<input type="number" name="{escape(col)}" step="{step}"{min_attr}{max_attr} required>'
        else:
            options = SCHEMA.get("categorical_values", {}).get(col, [])
            if options:
                choices = "".join(f'<option value="{escape(str(v), quote=True)}">{escape(str(v))}</option>' for v in options)
                control = f'<select name="{escape(col)}" required>{choices}</select>'
            else:
                control = f'<input name="{escape(col)}" required>'
        controls.append(f'<label>{label}{control}</label>')
    result = f'<div class="result">{message}</div>' if message else ""
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crop Yield Predictor</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f1;color:#1d3028;font:16px system-ui,sans-serif}}
main{{max-width:620px;margin:7vh auto;padding:32px;background:white;border-radius:18px;box-shadow:0 12px 40px #183c2418}}
h1{{margin:0 0 8px;font-size:30px}}p{{color:#617168;line-height:1.5}}form{{display:grid;gap:18px;margin-top:26px}}
label{{display:grid;gap:7px;font-weight:600}}input,select{{width:100%;padding:12px;border:1px solid #cbd6ce;border-radius:9px;font:inherit}}
button{{border:0;border-radius:9px;padding:13px;background:#28734c;color:white;font:600 16px system-ui;cursor:pointer}}
.result{{margin-top:20px;padding:16px;border-radius:10px;background:#e8f4eb;font-size:18px;font-weight:600}}
.note{{font-size:13px;margin-top:20px}}
</style><main><h1>Crop Yield Predictor</h1>
<p>Enter field conditions to get a yield estimate from the saved model.</p>
<form method="post">{''.join(controls)}<button type="submit">Predict yield</button></form>
{result}<p class="note">For model testing only. The training data may not represent real farms.</p></main></html>'''


class Handler(BaseHTTPRequestHandler):
    def respond(self, content: str, status: int = 200) -> None:
        body = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.respond(page())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        fields = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True)
        values = {col: fields.get(col, [""])[0].strip() for col in SCHEMA["input_features"]}
        try:
            row = {}
            for col in SCHEMA["input_features"]:
                if not values[col]:
                    raise ValueError(f"{col.replace('_', ' ')} is required.")
                row[col] = float(values[col]) if col in SCHEMA["numeric_inputs"] else values[col]
            raw = pd.DataFrame([row], columns=SCHEMA["input_features"])
            X, status = inference.prepare_inputs(raw, SCHEMA)
            if status.iloc[0] == inference.STATUS_INVALID:
                raise ValueError("Please check that every input is valid.")
            X_fe = inference.apply_features(X, FEATURE_FUNCTION, ENGINEERED)
            prediction = inference.predict(PIPELINE, X, X_fe)[0]
            unit = escape(str(META.get("unit", "tons per hectare")))
            message = f"Estimated yield: {prediction:.3f} {unit}"
            if status.iloc[0] == inference.STATUS_UNSEEN:
                message += " (contains a category not seen during training)"
        except (ValueError, inference.InferenceError) as exc:
            message = f"Error: {escape(str(exc))}"
        self.respond(page(message))

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    host, port = "127.0.0.1", 8000
    print(f"Open http://{host}:{port} in your browser (Ctrl+C to stop).")
    try:
        HTTPServer((host, port), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
