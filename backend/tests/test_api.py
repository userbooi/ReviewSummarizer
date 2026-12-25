URL = "/api/v1/summarize"
REVIEWS = ["Great food.", "Slow service.", "Fair prices."]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_summarize_returns_summary(client):
    r = client.post(URL, json={"texts": REVIEWS, "business_name": "Cafe"})
    assert r.status_code == 200
    assert r.json() == {"business_name": "Cafe", "review_count": 3, "summary": "fake summary"}


def test_summarize_passes_texts_to_summarizer(client, fake_summarizer):
    client.post(URL, json={"texts": REVIEWS, "business_name": "Cafe"})
    assert fake_summarizer.calls == [REVIEWS]


def test_summarize_single_review(client):
    r = client.post(URL, json={"texts": ["Only one."], "business_name": "Cafe"})
    assert r.status_code == 200
    assert r.json()["review_count"] == 1


def test_empty_texts_rejected(client, fake_summarizer):
    r = client.post(URL, json={"texts": [], "business_name": "Cafe"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "texts"]
    assert fake_summarizer.calls == []


def test_missing_texts_rejected(client):
    r = client.post(URL, json={"business_name": "Cafe"})
    assert r.status_code == 422


def test_missing_business_name_rejected(client):
    r = client.post(URL, json={"texts": REVIEWS})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "business_name"]


def test_texts_must_be_strings(client):
    r = client.post(URL, json={"texts": [{"not": "a string"}], "business_name": "Cafe"})
    assert r.status_code == 422


def test_get_not_allowed(client):
    assert client.get(URL).status_code == 405


def test_lifespan_uses_configured_model_path(client, fake_summarizer):
    from app.config import get_settings

    assert fake_summarizer.summarizer_path == get_settings().summarizer_path


def test_cors_allows_frontend(client):
    from app.config import get_settings

    origin = get_settings().frontend_url
    r = client.options(URL, headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == origin


def test_cors_blocks_other_origins(client):
    r = client.options(URL, headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


def test_45_reviews_allowed(client):
    r = client.post(URL, json={"texts": ["Fine."] * 45, "business_name": "Cafe"})
    assert r.status_code == 200


def test_too_many_reviews_rejected(client, fake_summarizer):
    r = client.post(URL, json={"texts": ["Fine."] * 46, "business_name": "Cafe"})
    assert r.status_code == 422
    assert fake_summarizer.calls == []


def test_overlong_review_rejected(client):
    r = client.post(URL, json={"texts": ["a" * 5001], "business_name": "Cafe"})
    assert r.status_code == 422


def test_empty_review_rejected(client):
    r = client.post(URL, json={"texts": ["Good.", ""], "business_name": "Cafe"})
    assert r.status_code == 422
