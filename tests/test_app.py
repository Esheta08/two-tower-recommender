"""Tests for the demo web app and the recommender methods it uses."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from twotower.app import ApiError, load_api, make_server
from twotower.recommend import pretty_title
from twotower.train import main as train_main


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    d = tmp_path_factory.mktemp("app")
    import os

    cwd = os.getcwd()
    os.chdir(d)
    try:
        train_main(["--synthetic", "--epochs", "1", "--batch-size", "256", "--out", "art", "--history-encoder", "mean"])
        yield load_api(d / "art")
    finally:
        os.chdir(cwd)


def test_pretty_title():
    assert pretty_title("Godfather, The (1972)") == ("The Godfather", 1972)
    assert pretty_title("Bug's Life, A (1998)") == ("A Bug's Life", 1998)
    assert pretty_title("Seven (Se7en) (1995)") == ("Seven (Se7en)", 1995)
    assert pretty_title("No Year Here") == ("No Year Here", None)


def test_info_and_search(api):
    info = api.handle("GET", "/api/info", {}, None)
    assert info["n_movies"] == 500 and info["n_users"] == 600
    assert info["test"]["recall@10"] is not None
    res = api.handle("GET", "/api/search", {"q": ["synthetic movie 12"], "limit": ["5"]}, None)["results"]
    assert res and all("Synthetic Movie 12" in m["title"] for m in res)
    assert api.handle("GET", "/api/search", {"q": [""]}, None)["results"] == []


def test_user_endpoint(api):
    d = api.handle("GET", "/api/user/1", {"k": ["7"]}, None)
    assert len(d["recommendations"]) == 7
    assert len(d["recent"]) <= 20
    seen = set(i for i in api.rec.meta["sequences"][1].tolist())
    assert not seen & {m["id"] for m in d["recommendations"]}
    with pytest.raises(ApiError) as e:
        api.handle("GET", "/api/user/99999", {}, None)
    assert e.value.status == 404


def test_recommend_for_own_history(api):
    d = api.handle("POST", "/api/recommend", {}, {"items": [3, 1, 2], "k": 5})
    for key in ("two_tower", "closest_to_picks"):
        ids = [m["id"] for m in d[key]]
        assert len(ids) == 5 and not {1, 2, 3} & set(ids)
    empty = api.handle("POST", "/api/recommend", {}, {"items": []})
    assert len(empty["two_tower"]) == 10 and empty["closest_to_picks"] == []
    for bad in ({"items": "1,2"}, {"items": [0]}, {"items": [1], "k": "5"}, {"items": list(range(1, 200))}):
        with pytest.raises(ApiError):
            api.handle("POST", "/api/recommend", {}, bad)


def test_untrained_movies_are_not_recommended(api):
    rec = api.rec
    hidden = [i for i, _ in rec.for_history([3, 1, 2], k=5)]
    before = rec.untrained
    try:
        rec.untrained = np.append(before, hidden)
        again = [i for i, _ in rec.for_history([3, 1, 2], k=5)]
        closest = [i for i, _ in rec.closest_to_items([3, 1, 2], k=5)]
    finally:
        rec.untrained = before
    assert len(again) == 5 and not set(hidden) & set(again + closest)


def test_similar_endpoint(api):
    d = api.handle("GET", "/api/similar/5", {"k": ["4"]}, None)
    assert d["movie"]["id"] == 5 and len(d["similar"]) == 4 and 5 not in [m["id"] for m in d["similar"]]
    with pytest.raises(ApiError):
        api.handle("GET", "/api/similar/0", {}, None)


def test_http_round_trip(api):
    server = make_server(api, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Two-Tower Movie Recommender" in page
        assert json.load(urllib.request.urlopen(base + "/api/user/2"))["user"] == 2
        req = urllib.request.Request(base + "/api/recommend", data=json.dumps({"items": [1, 2]}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert len(json.load(urllib.request.urlopen(req))["two_tower"]) == 10
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/nope")
        assert e.value.code == 404 and "error" in json.load(e.value)
    finally:
        server.shutdown()
