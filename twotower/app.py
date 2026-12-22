"""Local demo web app for the trained recommender. Uses only the standard library.

    python -m twotower.app            # then open http://localhost:8000

JSON API (all responses are JSON):
    GET  /api/info                      model and dataset summary, test metrics
    GET  /api/search?q=matrix&limit=8   movies whose title matches
    GET  /api/random-user               a random MovieLens user id
    GET  /api/user/<id>?k=10            a user's recent history and recommendations
    GET  /api/similar/<movie_id>?k=10   nearest movies in item-vector space
    POST /api/recommend {"items": [..], "k": 10}
                                        recommendations for a hand-made history (oldest first)
"""
from __future__ import annotations

import argparse
import json
import random
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .recommend import Recommender

STATIC = Path(__file__).parent / "static"
MAX_K = 50
MAX_HISTORY = 100


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


def _int(value: str | None, name: str, default: int | None = None) -> int:
    if value is None:
        if default is None:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"missing {name}")
        return default
    try:
        return int(value)
    except ValueError:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{name} must be a whole number") from None


class DemoApi:
    """The app's logic, kept apart from HTTP so it is easy to test."""

    def __init__(self, rec: Recommender, metrics: dict | None):
        self.rec = rec
        self.metrics = metrics or {}

    def info(self) -> dict:
        test = self.metrics.get("test", {})
        pop = self.metrics.get("test_popularity", {})
        return {
            "n_users": len(self.rec.user_idx),
            "n_movies": self.rec.n_items,
            "history_encoder": self.rec.config.get("history_encoder", "mean"),
            "max_history": self.rec.meta["max_hist"],
            "index_backend": self.rec.index.backend,
            "test": {k: test.get(k) for k in ("recall@10", "recall@50", "ndcg@10")},
            "test_popularity": {k: pop.get(k) for k in ("recall@10", "recall@50", "ndcg@10")},
        }

    def search(self, q: str, limit: int) -> dict:
        limit = max(1, min(limit, 25))
        return {"results": [self.rec.item_info(i) for i in self.rec.search(q, limit)]}

    def random_user(self) -> dict:
        return {"user": random.choice(list(self.rec.user_idx))}

    def user(self, raw_id: int, k: int) -> dict:
        try:
            seq, recs = self.rec.for_user(raw_id, k)
        except KeyError:
            raise ApiError(HTTPStatus.NOT_FOUND, f"No user {raw_id}. Users are numbered 1 to {len(self.rec.user_idx)}.") from None
        recent = seq[-self.rec.meta["max_hist"]:][::-1]
        return {
            "user": raw_id,
            "n_rated": len(seq),
            "recent": [self.rec.item_info(i) for i in recent],
            "recommendations": [self.rec.item_info(i, s) for i, s in recs],
        }

    def similar(self, item: int, k: int) -> dict:
        try:
            recs = self.rec.similar_to_item(item, k)
        except ValueError as e:
            raise ApiError(HTTPStatus.NOT_FOUND, str(e)) from None
        return {"movie": self.rec.item_info(item), "similar": [self.rec.item_info(i, s) for i, s in recs]}

    def recommend(self, body: dict) -> dict:
        items = body.get("items")
        if not isinstance(items, list) or not all(isinstance(i, int) for i in items):
            raise ApiError(HTTPStatus.BAD_REQUEST, '"items" must be a list of movie ids')
        if len(items) > MAX_HISTORY:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"at most {MAX_HISTORY} movies")
        k = body.get("k", 10)
        if not isinstance(k, int):
            raise ApiError(HTTPStatus.BAD_REQUEST, '"k" must be a whole number')
        k = max(1, min(k, MAX_K))
        try:
            two_tower = self.rec.for_history(items, k)
            closest = self.rec.closest_to_items(items, k)
        except ValueError as e:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(e)) from None
        return {
            "two_tower": [self.rec.item_info(i, s) for i, s in two_tower],
            "closest_to_picks": [self.rec.item_info(i, s) for i, s in closest],
        }

    def handle(self, method: str, path: str, query: dict[str, list[str]], body: dict | None) -> dict:
        q = lambda name: query.get(name, [None])[0]  # noqa: E731
        k = max(1, min(_int(q("k"), "k", 10), MAX_K))
        if method == "GET":
            if path == "/api/info":
                return self.info()
            if path == "/api/search":
                return self.search(q("q") or "", _int(q("limit"), "limit", 8))
            if path == "/api/random-user":
                return self.random_user()
            if m := re.fullmatch(r"/api/user/(-?\d+)", path):
                return self.user(int(m.group(1)), k)
            if m := re.fullmatch(r"/api/similar/(-?\d+)", path):
                return self.similar(int(m.group(1)), k)
        elif method == "POST" and path == "/api/recommend":
            return self.recommend(body or {})
        raise ApiError(HTTPStatus.NOT_FOUND, f"No such endpoint: {method} {path}")


def make_handler(api: DemoApi) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _json(self, status: int, obj: dict) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _dispatch(self, method: str) -> None:
            url = urlparse(self.path)
            if method == "GET" and url.path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                return
            body = None
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                if length > 100_000:
                    self._json(413, {"error": "request too large"})
                    return
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except json.JSONDecodeError:
                    self._json(400, {"error": "body must be JSON"})
                    return
                if not isinstance(body, dict):
                    self._json(400, {"error": "body must be a JSON object"})
                    return
            try:
                self._json(200, api.handle(method, url.path, parse_qs(url.query), body))
            except ApiError as e:
                self._json(e.status, {"error": str(e)})

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def log_message(self, fmt: str, *args) -> None:  # keep the console quiet
            pass

    return Handler


def load_api(artifacts: str | Path = "artifacts") -> DemoApi:
    artifacts = Path(artifacts)
    if not (artifacts / "model.pt").exists():
        raise SystemExit(f"No trained model in {artifacts}/. Run: python -m twotower.train")
    metrics_path = artifacts / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    return DemoApi(Recommender(artifacts), metrics)


def make_server(api: DemoApi, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(api))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    server = make_server(load_api(args.artifacts), args.host, args.port)
    print(f"Demo running at http://localhost:{server.server_address[1]}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
