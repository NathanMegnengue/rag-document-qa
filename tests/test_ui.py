"""The demo page, /config and the per-request retrieval mode."""

from tests.conftest import make_pdf


def upload(client, pages):
    files = {"file": ("doc.pdf", make_pdf(pages), "application/pdf")}
    return client.post("/documents", files=files).json()


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()


def test_config_lists_the_available_modes(client):
    body = client.get("/config").json()
    assert body["modes"] == ["dense", "hybrid"]  # no reranker loaded in the test settings
    assert body["default_mode"] == "hybrid" and body["auth_required"] is False


def test_ask_can_override_the_mode(client):
    doc = upload(client, ["Alpha page one", "Alpha page two"])
    r = client.post(f"/documents/{doc['id']}/ask?mode=dense", json={"question": "q"})
    assert r.status_code == 200
    assert r.json()["mode"] == "dense" and r.json()["latency_ms"] >= 0


def test_unknown_or_unavailable_mode_is_422(client):
    doc = upload(client, ["Alpha page one"])
    for mode in ("magic", "hybrid_rerank"):
        r = client.post(f"/documents/{doc['id']}/ask?mode={mode}", json={"question": "q"})
        assert r.status_code == 422, mode
