from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import benchmarks.conftest as benchmark_config
from benchmarks.xfail_whitelist import HPCC_XFAIL_PREFIXES, HPCC_XFAILS

pytestmark = pytest.mark.smoke


def _make_item(nodeid: str) -> SimpleNamespace:
    return SimpleNamespace(nodeid=nodeid, add_marker=Mock())


def test_hpcc_benchmark_xfail_allowlist_matches_normalized_nodeids(monkeypatch) -> None:
    monkeypatch.setattr(benchmark_config, "is_hpcc", lambda: True)
    nodeid = next(iter(HPCC_XFAILS))
    known = _make_item(nodeid.removeprefix("benchmarks/"))
    unknown = _make_item("ops/bench_unknown.py::test_unknown")

    benchmark_config._apply_hpcc_xfails([known, unknown])

    known.add_marker.assert_called_once()
    marker = known.add_marker.call_args.args[0].mark
    assert marker.name == "xfail"
    assert marker.kwargs["strict"] is False
    assert marker.kwargs["reason"].startswith("HPCC: ")
    unknown.add_marker.assert_not_called()


def test_hpcc_benchmark_xfail_allowlist_is_inactive_off_hpcc(monkeypatch) -> None:
    monkeypatch.setattr(benchmark_config, "is_hpcc", lambda: False)
    item = _make_item(next(iter(HPCC_XFAILS)))

    benchmark_config._apply_hpcc_xfails([item])

    item.add_marker.assert_not_called()


def test_hpcc_benchmark_xfail_prefix_matches_parameterized_cases(monkeypatch) -> None:
    monkeypatch.setattr(benchmark_config, "is_hpcc", lambda: True)
    prefix = next(iter(HPCC_XFAIL_PREFIXES), "benchmarks/ops/bench_example.py::test_case")
    if not HPCC_XFAIL_PREFIXES:
        monkeypatch.setitem(benchmark_config.HPCC_XFAIL_PREFIXES, prefix, "test reason")
    known = _make_item(f"{prefix}[case-1]")

    benchmark_config._apply_hpcc_xfails([known])

    known.add_marker.assert_called_once()
    marker = known.add_marker.call_args.args[0].mark
    assert marker.name == "xfail"
    assert marker.kwargs["strict"] is False
