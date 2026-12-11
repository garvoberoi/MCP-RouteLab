import json
import sys

import pytest

from mcp_routelab.errors import DatasetError, MissingDependencyError
from mcp_routelab.evaluation.plotting import load_scaling, plot_scaling


def summary(hit5, mrr):
    return {"n": 10, "hit_at": {"1": 0.1, "3": 0.2, "5": hit5, "10": 0.5}, "mrr": mrr}


@pytest.fixture
def results_file(tmp_path):
    payload = {
        "metadata": {},
        "results": {
            "1000": {"bm25": summary(0.4, 0.3), "dense": summary(0.6, 0.5)},
            "300": {"bm25": summary(0.5, 0.4), "dense": summary(0.7, 0.6)},
        },
    }
    path = tmp_path / "scaling.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_sizes_are_loaded_as_sorted_integers(results_file):
    assert list(load_scaling(results_file)) == [300, 1000]


def test_missing_results_file_raises(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_scaling(tmp_path / "nope.json")


def test_chart_is_written_as_a_png(results_file, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "docs" / "chart.png"
    plot_scaling(results_file, out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_missing_matplotlib_gives_a_helpful_error(results_file, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(MissingDependencyError, match="plots"):
        plot_scaling(results_file, tmp_path / "chart.png")
