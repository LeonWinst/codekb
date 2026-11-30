"""Pagination and compact projection for the MCP list tools.

list_spaces / list_hyperspaces return a bounded, compact page so large
deployments don't blow past a client's context budget. Authz is off here (the
filtering path is covered in test_authz_mcp_tools); these tests pin the
envelope shape, projection, ordering, and paging-bound behaviour.

Tools are plain async functions, so we call them directly and stub the service
and the authz switch. No MCP transport is spun up.
"""

import asyncio
import json
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from src.mcp.tools import query_tools


def _call(coro):
    return asyncio.run(coro)


def _svc_with_spaces(spaces):
    svc = MagicMock()
    svc.list_spaces.return_value = spaces
    return svc


def _env(svc):
    """Authz off: filter_readable_spaces passes everything through."""
    stack = ExitStack()
    stack.enter_context(
        patch("src.mcp.tools.common.require_authorization", return_value=False)
    )
    stack.enter_context(
        patch("src.service.codekb_service.CodeKBService.instance", return_value=svc)
    )
    return stack


def _spaces(n):
    # Full 21-field-ish records; the tool must project these down.
    return [
        {
            "space_id": f"space-{i:03d}",
            "space_name": f"Space {i}",
            "status": "READY",
            "component_count": i,
            "languages": ["python", "go"],
            "git_url": "https://example.com/repo.git",
            "created_by_sub": "sub-xyz",
        }
        for i in range(n)
    ]


def test_list_spaces_envelope_and_projection():
    svc = _svc_with_spaces(_spaces(3))
    with _env(svc):
        out = json.loads(_call(query_tools.list_spaces()))
    assert set(out) == {
        "total",
        "offset",
        "limit",
        "returned",
        "has_more",
        "next_offset",
        "items",
    }
    assert out["total"] == 3
    assert out["returned"] == 3
    # A single complete page: no continuation, no truncation note.
    assert out["has_more"] is False
    assert out["next_offset"] is None
    assert "note" not in out
    # Only the compact fields survive — heavy/internal fields are dropped.
    assert set(out["items"][0]) == {"space_id", "space_name", "status"}
    assert "git_url" not in out["items"][0]
    assert "component_count" not in out["items"][0]


def test_list_spaces_truncated_page_signals_continuation():
    svc = _svc_with_spaces(_spaces(250))
    with _env(svc):
        out = json.loads(_call(query_tools.list_spaces(offset=0)))
    assert out["has_more"] is True
    assert out["next_offset"] == 100
    # The note restates the continuation in prose and names the detail tool.
    assert "offset=100" in out["note"]
    assert "get_space_details" in out["note"]


def test_list_spaces_last_page_has_no_continuation():
    svc = _svc_with_spaces(_spaces(250))
    with _env(svc):
        out = json.loads(_call(query_tools.list_spaces(offset=200)))
    assert out["returned"] == 50
    assert out["has_more"] is False
    assert out["next_offset"] is None
    assert "note" not in out


def test_list_spaces_page_size_caps_page():
    svc = _svc_with_spaces(_spaces(250))
    with _env(svc):
        out = json.loads(_call(query_tools.list_spaces()))
    assert out["total"] == 250
    assert out["limit"] == 100
    assert out["returned"] == 100
    assert out["items"][0]["space_id"] == "space-000"


def test_list_spaces_offset_walks_pages_in_stable_order():
    svc = _svc_with_spaces(_spaces(250))
    with _env(svc):
        page1 = json.loads(_call(query_tools.list_spaces(offset=0)))
        page2 = json.loads(_call(query_tools.list_spaces(offset=100)))
        page3 = json.loads(_call(query_tools.list_spaces(offset=200)))
    ids = (
        [s["space_id"] for s in page1["items"]]
        + [s["space_id"] for s in page2["items"]]
        + [s["space_id"] for s in page3["items"]]
    )
    # Contiguous, ordered, no gaps or overlaps across page seams.
    assert ids == [f"space-{i:03d}" for i in range(250)]
    assert page3["returned"] == 50


def test_list_spaces_offset_past_end_is_empty_not_error():
    svc = _svc_with_spaces(_spaces(10))
    with _env(svc):
        out = json.loads(_call(query_tools.list_spaces(offset=1000)))
    assert out["total"] == 10
    assert out["returned"] == 0
    assert out["items"] == []


def test_list_spaces_clamps_bad_offset():
    svc = _svc_with_spaces(_spaces(150))
    with _env(svc):
        negative = json.loads(_call(query_tools.list_spaces(offset=-5)))
        as_string = json.loads(_call(query_tools.list_spaces(offset="100")))
        unparseable = json.loads(_call(query_tools.list_spaces(offset="abc")))
    assert negative["offset"] == 0
    assert as_string["offset"] == 100
    assert as_string["returned"] == 50
    assert unparseable["offset"] == 0


def test_list_spaces_page_size_comes_from_config():
    svc = _svc_with_spaces(_spaces(30))
    with _env(svc), patch(
        "src.mcp.tools.query_tools.get_positive_int", return_value=20
    ) as page_size:
        out = json.loads(_call(query_tools.list_spaces()))
    page_size.assert_called_with("mcp.list_page_size")
    assert out["limit"] == 20
    assert out["returned"] == 20
    assert out["next_offset"] == 20


def test_list_spaces_orders_unsorted_input():
    svc = _svc_with_spaces(
        [
            {"space_id": "charlie", "space_name": "C", "status": "READY"},
            {"space_id": "alpha", "space_name": "A", "status": "READY"},
            {"space_id": "bravo", "space_name": "B", "status": "READY"},
        ]
    )
    with _env(svc):
        out = json.loads(_call(query_tools.list_spaces()))
    assert [s["space_id"] for s in out["items"]] == ["alpha", "bravo", "charlie"]


def test_list_hyperspaces_envelope_and_projection():
    svc = MagicMock()
    svc.list_hyperspaces.return_value = [
        {
            "hyperspace_id": "hs-b",
            "name": "B",
            "space_ids": ["s1", "s2"],
            "invalid": False,
            "missing_space_ids": [],
            "hyperspace_overview_docs": ["a very large synthesized overview"],
            "overview_member_snapshot": [{"space_id": "s1"}],
            "spaces": [{"space_id": "s1", "status": "READY"}],
        },
        {
            "hyperspace_id": "hs-a",
            "name": "A",
            "space_ids": ["s3"],
            "invalid": True,
            "missing_space_ids": ["gone"],
        },
    ]
    stack = ExitStack()
    stack.enter_context(
        patch("src.service.codekb_service.CodeKBService.instance", return_value=svc)
    )
    with stack:
        out = json.loads(_call(query_tools.list_hyperspaces()))
        # A truncated page names the hyperspace detail tool in its note.
        with patch("src.mcp.tools.query_tools.get_positive_int", return_value=1):
            page = json.loads(_call(query_tools.list_hyperspaces(offset=0)))
    assert out["total"] == 2
    assert [h["hyperspace_id"] for h in out["items"]] == ["hs-a", "hs-b"]
    first = out["items"][0]
    assert set(first) == {
        "hyperspace_id",
        "name",
        "space_ids",
        "invalid",
        "missing_space_ids",
    }
    # Heavy overview payloads are not serialised into the list view.
    assert "hyperspace_overview_docs" not in out["items"][1]
    assert "overview_member_snapshot" not in out["items"][1]
    assert "spaces" not in out["items"][1]
    # Full page here: no continuation.
    assert out["has_more"] is False
    assert page["has_more"] is True
    assert page["next_offset"] == 1
    assert "get_hyperspace_details" in page["note"]
