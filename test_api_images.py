from dataclasses import dataclass
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def service(monkeypatch):
    provider = Mock()
    provider.base_url = "https://mangakatana.com"
    provider.get_chapter_images.return_value = [
        "https://i1.mangakatana.com/page-1.jpg",
        "https://i1.mangakatana.com/page-2.jpg",
    ]
    monkeypatch.setattr(main, "_image_provider", lambda name: provider)
    return TestClient(main.app), provider


def test_images_keep_reading_order_and_close_session(service):
    client, provider = service
    chapter = "https://mangakatana.com/manga/one-piece.49/c1"
    response = client.get("/providers/mangakatana/images", params={"chapter_id": chapter})
    assert response.status_code == 200
    assert response.json()["images"] == [
        "https://i1.mangakatana.com/page-1.jpg",
        "https://i1.mangakatana.com/page-2.jpg",
    ]
    provider.get_chapter_images.assert_called_once_with(chapter)
    provider.session.close.assert_called_once()


@pytest.mark.parametrize("chapter", [
    "http://127.0.0.1/private", "https://example.com/chapter",
    "https://mangakatana.com.evil.example/chapter",
    "https://mangakatana.com@127.0.0.1/chapter",
    "https://mangakatana.com:8443/chapter", "//127.0.0.1/chapter",
    "https://mangakatana.com\\@127.0.0.1/chapter",
])
def test_foreign_or_unsafe_chapter_url_is_rejected(service, chapter):
    client, provider = service
    response = client.get("/providers/mangakatana/images", params={"chapter_id": chapter})
    assert response.status_code == 422
    provider.get_chapter_images.assert_not_called()
    provider.session.close.assert_called_once()


def test_native_chapter_id_is_supported(service):
    client, provider = service
    assert client.get("/providers/mangakatana/images", params={"chapter_id": "chapter-123"}).status_code == 200
    provider.get_chapter_images.assert_called_once_with("chapter-123")


def test_source_failure_does_not_leak_exception(service):
    client, provider = service
    provider.get_chapter_images.side_effect = RuntimeError("internal details")
    response = client.get("/providers/mangakatana/images", params={"chapter_id": "123"})
    assert response.status_code == 502
    assert "internal details" not in response.text
    provider.session.close.assert_called_once()


def test_invalid_image_result_is_rejected(service):
    client, provider = service
    provider.get_chapter_images.return_value = "not a list"
    assert client.get("/providers/mangakatana/images", params={"chapter_id": "123"}).status_code == 502


def test_search_tuple_serializes_models():
    @dataclass
    class Hit:
        title: str
        manga_id: str

    assert main._serialize_item(([Hit("One Piece", "one-piece.49")], False)) == [
        [{"title": "One Piece", "manga_id": "one-piece.49"}], False,
    ]


def test_unknown_provider_is_rejected():
    assert TestClient(main.app).get("/providers/does-not-exist/images", params={"chapter_id": "123"}).status_code == 404