#!/usr/bin/env python
"""Pri-Dict backend (Flask). Serves the JSON API and the dashboard.

    python app.py                    # http://127.0.0.1:8000
    python app.py --port 9000
"""
from __future__ import annotations

import argparse
import logging

from flask import Flask, jsonify, request, send_from_directory

from pridict import __version__, config
from pridict import sentiment as sentiment_mod
from pridict.data import DataUnavailable, candidates
from pridict.model import ModelNotFound
from pridict.service import analyze_ticker, history_payload, predictor, universe_payload

log = logging.getLogger("pridict")


def create_app() -> Flask:
    app = Flask(__name__, static_folder=str(config.FRONTEND_DIR), static_url_path="/static")
    app.json.sort_keys = False

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return send_from_directory(config.FRONTEND_DIR, "index.html")

    # ------------------------------------------------------------------ API
    @app.get("/api/health")
    def health():
        try:
            p = predictor()
            return {"status": "ok", "version": __version__, "model_loaded": True,
                    "trained_utc": p.meta["trained_utc"], "offline_mode": config.OFFLINE,
                    "version_warning": p.version_warning}
        except ModelNotFound as e:
            return {"status": "degraded", "model_loaded": False, "error": str(e)}, 503

    @app.get("/api/stocks")
    def stocks():
        return {"stocks": universe_payload()}

    @app.get("/api/model/info")
    def model_info():
        return predictor().info()

    @app.get("/api/predict/<ticker>")
    def predict_get(ticker):
        return analyze_ticker(ticker, request.args.get("as_of") or None)

    @app.post("/api/predict")
    def predict_post():
        body = request.get_json(silent=True) or {}
        ticker = body.get("ticker")
        if not ticker:
            return {"error": "JSON body must include 'ticker'"}, 400
        return analyze_ticker(str(ticker), body.get("as_of") or None)

    @app.get("/api/history/<ticker>")
    def history(ticker):
        days = request.args.get("days", default=250, type=int)
        return history_payload(ticker, days, request.args.get("as_of") or None)

    @app.get("/api/sentiment/<ticker>")
    def sentiment(ticker):
        resolved = candidates(ticker)[0]
        return {"ticker": resolved, **sentiment_mod.analyse(resolved)}

    # ------------------------------------------------------------------ errors
    @app.errorhandler(ValueError)
    def bad_request(e):
        return jsonify(error=str(e)), 400

    @app.errorhandler(DataUnavailable)
    def no_data(e):
        return jsonify(error=str(e)), 404

    @app.errorhandler(ModelNotFound)
    def no_model(e):
        return jsonify(error=str(e)), 503

    @app.errorhandler(404)
    def not_found(e):
        return jsonify(error="Not found"), 404

    @app.errorhandler(Exception)
    def unexpected(e):
        log.exception("Unhandled error")
        return jsonify(error=f"Internal error: {type(e).__name__}"), 500

    return app


app = create_app()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pri-Dict server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        p = predictor()
        print(f"Models loaded (trained {p.meta['trained_utc']} UTC) - no training at startup.")
        if p.version_warning:
            print("WARNING:", p.version_warning)
    except ModelNotFound as e:
        print("WARNING:", e)
    print(f"Open http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
