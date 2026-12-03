from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from fastapi.testclient import TestClient
import main


@pytest.mark.parametrize("path,params,method", [
    ("search", {"q": "One Piece"}, "search"),
    ("manga", {"manga_id": "one-piece.49"}, "get_manga_info"),
    ("chapters", {"manga_id": "one-piece.49"}, "get_chapters"),
])
def test_read_loads_only_selected_provider_and_closes_client(monkeypatch, path, params, method):
    provider = Mock()
    provider.base_url = "https://mangakatana.com"
    getattr(provider, method).return_value = []
    load = Mock(return_value=provider)
    monkeypatch.setattr(main, "_image_provider", load)
    monkeypatch.setattr(main, "_get_providers", Mock(side_effect=AssertionError("Must not instantiate all plugins")))
    assert TestClient(main.app).get(f"/providers/mangakatana/{path}", params=params).status_code == 200
    load.assert_called_once_with("mangakatana")
    provider.session.close.assert_called_once()


def test_failed_search_releases_client(monkeypatch):
    provider = Mock()
    provider.search.side_effect = RuntimeError("private information")
    monkeypatch.setattr(main, "_image_provider", lambda name: provider)
    response = TestClient(main.app).get("/providers/mangakatana/search", params={"q": "One Piece"})
    assert response.status_code == 502
    assert "private information" not in response.text
    provider.session.close.assert_called_once()


def test_discovery_does_not_construct_providers(monkeypatch):
    class Provider:
        def __init__(self):
            raise AssertionError("Discovery must not launch clients or browsers")
        def search(self, query): pass
        def get_chapters(self, manga): pass
        def get_chapter_images(self, chapter): pass
    Provider.__module__ = "providers.fake"
    module = SimpleNamespace(__name__="providers.fake", FakeProvider=Provider)
    monkeypatch.setattr(main.pkgutil, "iter_modules", lambda paths: [(None, "fake", False)])
    monkeypatch.setattr(main.importlib, "import_module", lambda name: module)
    assert main.list_providers()["fake"]["methods"] == ["search", "get_chapters", "get_chapter_images"]