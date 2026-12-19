from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import tests.conftest as test_config
from tests.xfail_whitelist import HPCC_XFAILS

pytestmark = pytest.mark.smoke


def _make_item(nodeid: str) -> SimpleNamespace:
    return SimpleNamespace(nodeid=nodeid, add_marker=Mock())


def test_hpcc_xfail_allowlist_matches_exact_nodeids(monkeypatch) -> None:
    monkeypatch.setattr(test_config, "is_hpcc", lambda: True)
    known_nodeid = next(iter(HPCC_XFAILS))
    known = _make_item(known_nodeid)
    unknown = _make_item("tests/ops/test_unknown.py::test_unknown")

    test_config._apply_hpcc_xfails([known, unknown])

    known.add_marker.assert_called_once()
    marker = known.add_marker.call_args.args[0].mark
    assert marker.name == "xfail"
    assert marker.kwargs["strict"] is False
    assert marker.kwargs["reason"].startswith("HPCC: ")
    unknown.add_marker.assert_not_called()


def test_hpcc_xfail_allowlist_is_inactive_off_hpcc(monkeypatch) -> None:
    monkeypatch.setattr(test_config, "is_hpcc", lambda: False)
    item = _make_item(next(iter(HPCC_XFAILS)))

    test_config._apply_hpcc_xfails([item])

    item.add_marker.assert_not_called()
