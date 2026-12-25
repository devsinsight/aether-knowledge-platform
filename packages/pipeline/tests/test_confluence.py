"""Contract tests for the Confluence adapter against a recorded-shape response (no network)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx

from aether_pipeline.adapters.confluence import ConfluenceReader, map_page, parse_page_properties

BASE = "https://devsinsight.atlassian.net/wiki"
PAGE = json.loads(
    (Path(__file__).parent / "fixtures" / "confluence_page_with_properties.json").read_text("utf-8")
)


def test_page_properties_are_read_from_the_details_macro() -> None:
    props = parse_page_properties(PAGE["body"]["storage"]["value"])
    assert props == {
        "key": "feature-ship-selection",
        "type": "feature",
        "state": "draft",
        "owner": "Lucía Ferrer",
    }


def test_page_maps_to_contract_with_provenance() -> None:
    """Criterion 1: chunks carry key, section, type, state and source (provider, ID, URL, version)."""
    item = map_page(PAGE, BASE)
    a = item.artifact
    assert a.key == "feature-ship-selection"
    assert a.artifact_type == "feature"
    assert a.section == "product"
    assert a.lifecycle.state == "draft"
    assert a.authority.owner == "Lucía Ferrer"
    assert (a.source.provider, a.source.provider_artifact_id, a.source.version) == (
        "confluence",
        "8192018",
        "2",
    )
    assert a.source.canonical_url == BASE + "/spaces/AETHER/pages/8192018/Ship+Selection"
    assert a.metadata_complete


def test_page_without_properties_is_flagged_not_invented() -> None:
    """Criterion 4: no Page Properties -> metadata_complete false, fields listed, state draft, no key."""
    page = copy.deepcopy(PAGE)
    page["body"]["storage"]["value"] = "<h1>Ship Selection</h1><p>No properties.</p>"
    a = map_page(page, BASE).artifact
    assert not a.metadata_complete
    assert set(a.missing_fields) == {"key", "artifact_type", "lifecycle.state"}
    assert a.lifecycle.state == "draft"
    assert a.key is None
    assert a.section == "product"  # still derived from the page tree


def test_nested_macros_inside_details_do_not_end_it_early() -> None:
    storage = (
        '<ac:structured-macro ac:name="details"><ac:rich-text-body><table><tbody>'
        '<tr><th><p>Key</p></th><td><p><ac:structured-macro ac:name="status"></ac:structured-macro>'
        "decision-adr-019</p></td></tr>"
        "<tr><th><p>State</p></th><td><p>validated</p></td></tr>"
        "</tbody></table></ac:rich-text-body></ac:structured-macro>"
    )
    assert parse_page_properties(storage) == {"key": "decision-adr-019", "state": "validated"}


def test_list_versions_pages_through_the_space_without_bodies() -> None:
    """Bug 128: REST v2 (the v1 content API answers 410 Gone); ancestors rebuilt from the parent chain."""

    def page_json(i: int) -> dict[str, object]:
        parent = (
            {"parentId": "1", "parentType": "page"} if i > 1 else {"parentId": "F", "parentType": "folder"}
        )
        return {"id": str(i), "title": f"Page {i}", "version": {"number": i % 3 + 1}, **parent}

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if path.endswith("/api/v2/spaces"):
            assert request.url.params["keys"] == "AETHER"
            return httpx.Response(200, json={"results": [{"id": "524290", "key": "AETHER"}]})
        if path.endswith("/api/v2/folders/F"):
            return httpx.Response(200, json={"id": "F", "title": "Home folder", "parentId": None})
        assert path == "/wiki/api/v2/spaces/524290/pages"
        cursor = request.url.params.get("cursor")
        ids = range(1, 251) if cursor is None else range(251, 281)
        links = {"next": "/wiki/api/v2/spaces/524290/pages?cursor=abc"} if cursor is None else {}
        return httpx.Response(200, json={"results": [page_json(i) for i in ids], "_links": links})

    reader = ConfluenceReader(BASE, "u", "t", client=httpx.Client(transport=httpx.MockTransport(handler)))
    items = list(reader.list_versions({"space": "AETHER"}))
    assert len(items) == 280 and items[0].version == "2"
    assert items[0].ancestor_titles == ("Home folder",)
    assert items[5].ancestor_titles == ("Home folder", "Page 1")
    listed = [r for r in requests if r.url.path.endswith("/pages")]
    assert [r.url.params.get("cursor") for r in listed] == [None, "abc"]
    assert listed[0].url.params["status"] == "current" and "body-format" not in listed[0].url.params
    assert not any("/rest/api/" in r.url.path for r in requests)
    assert sum(r.url.path.endswith("/folders/F") for r in requests) == 1  # a folder is read once


def test_read_maps_a_v2_page_with_both_bodies_and_its_ancestors() -> None:
    storage = PAGE["body"]["storage"]["value"]
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if path == "/wiki/api/v2/pages/8192018":
            fmt = request.url.params["body-format"]
            value = storage if fmt == "storage" else "<h1>Ship Selection</h1>"
            return httpx.Response(
                200,
                json={
                    "id": "8192018",
                    "title": "Ship Selection",
                    "status": "current",
                    "parentId": "20",
                    "parentType": "page",
                    "version": {"number": 2},
                    "body": {fmt: {"representation": fmt, "value": value}},
                    "_links": {"webui": "/spaces/AETHER/pages/8192018/Ship+Selection"},
                },
            )
        nodes = {"20": ("Section 3 - Product", "10"), "10": ("Project Aether Home", None)}
        node = path.rsplit("/", 1)[-1]
        title, parent = nodes[node]
        return httpx.Response(
            200, json={"id": node, "title": title, "parentId": parent, "parentType": "page"}
        )

    reader = ConfluenceReader(BASE, "u", "t", client=httpx.Client(transport=httpx.MockTransport(handler)))
    item = reader.read("8192018")
    a = item.artifact
    assert item.ancestor_titles == ("Project Aether Home", "Section 3 - Product")
    assert (a.key, a.section, a.source.version) == ("feature-ship-selection", "product", "2")
    assert a.source.canonical_url == BASE + "/spaces/AETHER/pages/8192018/Ship+Selection"
    assert not any("/rest/api/" in r.url.path for r in requests)
