import pytest
from fastapi.testclient import TestClient

from app import create_app
from metrics import histogram, js_distance

ROOT = "/features/latency"


def test_histogram_edges_are_half_open():
    assert histogram([0, 10], [-1, 0, 9, 10]) == [1, 2, 1]


def test_js_distance_known_cases():
    assert js_distance([1, 0], [0, 1]) == 1
    assert js_distance([2, 4], [4, 8]) == 0
    assert js_distance([1, 1], [1, 0]) == pytest.approx(0.5579230453)
    assert js_distance([1, 0], [1, 1]) == js_distance([1, 1], [1, 0])
    with pytest.raises(ValueError):
        js_distance([0, 0], [1, 0])


def test_persistence_and_report_states(tmp_path):
    path = tmp_path / "monitor.db"
    with TestClient(create_app(path)) as client:
        baseline = {"edges": [100], "values": [80] * 20}
        assert client.post(f"{ROOT}/baseline", json=baseline).status_code == 201
        assert client.post(f"{ROOT}/baseline", json=baseline).status_code == 409
        for window, values in {
            "same": [80] * 20,
            "new": [140] * 20,
            "small": [140],
        }.items():
            target = f"{ROOT}/windows/{window}"
            assert client.post(target, json={"values": values}).status_code == 201
            assert client.post(target, json={"values": values}).status_code == 409
    with TestClient(create_app(path)) as client:
        same = client.get(f"{ROOT}/windows/same").json()
        assert (same["status"], same["distance"]) == ("stable", 0)
        shifted = client.get(f"{ROOT}/windows/new").json()
        assert (shifted["status"], shifted["distance"]) == ("drift", 1)
        assert shifted["baseline_counts"] == [20, 0]
        assert shifted["window_counts"] == [0, 20]
        small = client.get(f"{ROOT}/windows/small").json()
        assert (small["status"], small["distance"]) == ("insufficient_data", None)
        assert client.get(f"{ROOT}/windows/missing").status_code == 404


def test_missing_baseline_and_invalid_input(tmp_path):
    with TestClient(create_app(tmp_path / "monitor.db")) as client:
        assert (
            client.post(f"{ROOT}/windows/new", json={"values": [1]}).status_code == 404
        )
        for edges, values in [([10, 10], [1] * 20), ([10], [1]), ([10], ["NaN"] * 20)]:
            assert (
                client.post(
                    f"{ROOT}/baseline", json={"edges": edges, "values": values}
                ).status_code
                == 422
            )
        assert (
            client.post(
                "/features/invalid.key/baseline",
                json={"edges": [10], "values": [1] * 20},
            ).status_code
            == 422
        )


def test_delete_removes_the_feature_and_allows_rebaseline(tmp_path):
    path = tmp_path / "monitor.db"
    baseline = {"edges": [100], "values": [80] * 20}
    with TestClient(create_app(path)) as client:
        assert client.post(f"{ROOT}/baseline", json=baseline).status_code == 201
        assert (
            client.post(f"{ROOT}/windows/w1", json={"values": [140] * 20}).status_code
            == 201
        )
        assert client.delete(f"/features/latency").status_code == 204
        assert client.get(f"{ROOT}/windows/w1").status_code == 404
        # the key is free again, so the feature can be rebaselined
        assert client.post(f"{ROOT}/baseline", json=baseline).status_code == 201
        assert client.delete("/features/absent").status_code == 404
