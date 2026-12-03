from __future__ import annotations

import importlib
import inspect
import pkgutil
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
PROVIDERS_DIR = BASE_DIR / "providers"
DOWNLOADS_DIR = BASE_DIR / "downloads"
DOWNLOADS_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="MangaForge API",
    description="HTTP API wrapper around MangaForge providers and core download/conversion modules.",
    version="0.1.0",
)

# In-memory job tracker for background downloads/conversions
JOBS: dict[str, dict[str, Any]] = {}


class DownloadRequest(BaseModel):
    provider: str = Field(..., description="Provider module/name inside providers/")
    manga_id_or_url: str = Field(..., description="Manga identifier or URL expected by the provider")
    chapters: list[str] | None = Field(
        default=None,
        description="Optional list of chapter IDs/URLs; omit to download all chapters",
    )
    output_format: str = Field(
        default="cbz",
        pattern="^(cbz|pdf|images)$",
        description="Target output format: cbz, pdf, or images",
    )


def _load_config() -> dict[str, Any]:
    """Load settings via core.config if available, without failing if signature differs."""
    try:
        config_mod = importlib.import_module("core.config")
        for attr in ("load_config", "get_config", "Config"):
            if hasattr(config_mod, attr):
                obj = getattr(config_mod, attr)
                return obj() if callable(obj) else {"config": obj}
    except Exception:
        pass
    return {}


def _instantiate_provider(module: Any, config: dict[str, Any]) -> Any:
    """Instantiate a provider class from a loaded module."""
    base_provider_cls = None
    try:
        base_mod = importlib.import_module("core.base_provider")
        base_provider_cls = getattr(base_mod, "BaseProvider", None)
    except Exception:
        base_provider_cls = None

    for _, cls in inspect.getmembers(module, inspect.isclass):
        if cls.__module__ != module.__name__:
            continue
        if base_provider_cls and issubclass(cls, base_provider_cls) and cls is not base_provider_cls:
            try:
                return cls(config) if config else cls()
            except TypeError:
                return cls()

    # Fallback: look for any class with a `search` method
    for _, cls in inspect.getmembers(module, inspect.isclass):
        if cls.__module__ == module.__name__ and hasattr(cls, "search"):
            try:
                return cls(config) if config else cls()
            except TypeError:
                return cls()

    return None


def _get_providers() -> dict[str, Any]:
    """Auto-discover provider plugins from the providers/ directory."""
    config = _load_config()
    discovered: dict[str, Any] = {}

    if not PROVIDERS_DIR.exists():
        return discovered

    for _, name, is_pkg in pkgutil.iter_modules([str(PROVIDERS_DIR)]):
        if is_pkg or name.startswith("_"):
            continue
        module_path = f"providers.{name}"
        try:
            module = importlib.import_module(module_path)
            instance = _instantiate_provider(module, config)
            if instance is not None:
                discovered[name] = instance
        except Exception as exc:
            discovered[name] = {"error": str(exc)}

    return discovered


def _serialize_item(item: Any) -> Any:
    """Convert dataclasses, Pydantic models, or custom model objects into JSON-safe dicts."""
    if hasattr(item, "model_dump"):
        return item.model_dump()
    if hasattr(item, "dict"):
        return item.dict()
    if hasattr(item, "__dataclass_fields__"):
        return {k: _serialize_item(v) for k, v in item.__dict__.items()}
    if isinstance(item, (list, tuple)):
        return [_serialize_item(x) for x in item]
    if isinstance(item, dict):
        return {k: _serialize_item(v) for k, v in item.items()}
    return item


def _run_download_job(job_id: str, req: DownloadRequest) -> None:
    """
    Execute download & format conversion in a background worker.
    Adapt the calls below to match core.downloader and core.converter in your repo.
    """
    JOBS[job_id]["status"] = "running"
    providers = _get_providers()
    provider = providers.get(req.provider)

    if provider is None or isinstance(provider, dict):
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = f"Provider '{req.provider}' not available"
        return

    try:
        # Step 1: Fetch chapter list (adapt method name/args to your provider implementation)
        chapters = provider.get_chapters(req.manga_id_or_url)
        if req.chapters:
            wanted = set(req.chapters)
            chapters = [
                ch for ch in chapters
                if str(getattr(ch, "id", getattr(ch, "url", ch))) in wanted
            ]

        # Step 2: Fetch images & invoke core.downloader / core.converter
        downloader_mod = importlib.import_module("core.downloader")
        converter_mod = importlib.import_module("core.converter")

        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["chapters_processed"] = len(chapters)
        JOBS[job_id]["modules_loaded"] = [downloader_mod.__name__, converter_mod.__name__]
    except Exception as exc:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(exc)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/providers")
def list_providers() -> dict[str, Any]:
    """Inspect plugins without starting a browser/client for each one."""
    result: dict[str, Any] = {}
    for _, name, is_pkg in pkgutil.iter_modules([str(PROVIDERS_DIR)]):
        if is_pkg or name.startswith("_") or name == "mock":
            continue
        try:
            module = importlib.import_module(f"providers.{name}")
            classes = [cls for _, cls in inspect.getmembers(module, inspect.isclass)
                       if cls.__module__ == module.__name__ and hasattr(cls, "search")]
            if classes:
                cls = classes[0]
                result[name] = {
                    "status": "ready", "class": cls.__name__,
                    "methods": [m for m in ("search", "get_manga_info", "get_chapters", "get_chapter_images")
                                if callable(getattr(cls, m, None))],
                }
        except Exception:
            result[name] = {"status": "error", "detail": "Provider unavailable"}
    return result


@app.get("/providers/{provider_name}/search")
def search_manga(
    provider_name: str,
    q: str = Query(..., min_length=1, description="Search query"),
) -> dict[str, Any]:
    return {"provider": provider_name, "query": q,
            "results": _read_provider(provider_name, "search", q, validate_id=False)}


@app.get("/providers/{provider_name}/manga")
def manga_info(
    provider_name: str,
    manga_id: str = Query(..., min_length=1, description="Manga ID or URL"),
) -> dict[str, Any]:
    return {"provider": provider_name, "manga": _read_provider(provider_name, "get_manga_info", manga_id)}


@app.get("/providers/{provider_name}/chapters")
def list_chapters(
    provider_name: str,
    manga_id: str = Query(..., min_length=1, description="Manga ID or URL"),
) -> dict[str, Any]:
    return {"provider": provider_name, "chapters": _read_provider(provider_name, "get_chapters", manga_id)}


def _read_provider(provider_name: str, method_name: str, value: str, validate_id: bool = True) -> Any:
    """One request uses one provider, and always releases its HTTP client."""
    provider = _image_provider(provider_name)
    try:
        if validate_id:
            _validate_chapter_id(provider, value)
        method = getattr(provider, method_name, None)
        if not callable(method):
            raise HTTPException(status_code=501, detail="Provider method unavailable")
        try:
            return _serialize_item(method(value))
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Manga source unavailable") from exc
    finally:
        close = getattr(getattr(provider, "session", None), "close", None)
        if callable(close):
            close()


def _image_provider(provider_name: str) -> Any:
    """Load only the requested plugin; don't open clients for every source."""
    available = {
        name for _, name, is_pkg in pkgutil.iter_modules([str(PROVIDERS_DIR)])
        if not is_pkg and not name.startswith("_") and name != "mock"
    }
    if provider_name not in available:
        raise HTTPException(status_code=404, detail="Provider not found")
    try:
        module = importlib.import_module(f"providers.{provider_name}")
        provider = _instantiate_provider(module, _load_config())
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Provider unavailable") from exc
    if provider is None:
        raise HTTPException(status_code=503, detail="Provider unavailable")
    return provider


def _validate_chapter_id(provider: Any, chapter_id: str) -> None:
    """Do not let this public endpoint fetch caller-supplied foreign URLs."""
    if chapter_id != chapter_id.strip() or any(ord(c) < 32 for c in chapter_id):
        raise HTTPException(status_code=422, detail="Invalid chapter ID")
    if "\\" in chapter_id or chapter_id.startswith("//"):
        raise HTTPException(status_code=422, detail="Invalid chapter ID")
    try:
        url = urlsplit(chapter_id)
        if not url.scheme:
            return  # Native provider IDs and relative paths are valid.
        base = urlsplit(str(getattr(provider, "base_url", "")))
        host = url.hostname or ""
        base_host = base.hostname or ""
        if (
            url.scheme != "https"
            or not base_host
            or not (host == base_host or host.endswith("." + base_host))
            or url.username is not None
            or url.password is not None
            or url.port not in (None, 443)
        ):
            raise HTTPException(status_code=422, detail="Chapter URL must belong to the provider")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid chapter URL") from exc


@app.get("/providers/{provider_name}/images")
def chapter_images(
    provider_name: str,
    chapter_id: str = Query(..., min_length=1, max_length=2000, description="chapter_id returned by /chapters"),
) -> dict[str, Any]:
    provider = _image_provider(provider_name)
    try:
        _validate_chapter_id(provider, chapter_id)
        method = getattr(provider, "get_chapter_images", None)
        if not callable(method):
            raise HTTPException(status_code=501, detail="Provider does not implement get_chapter_images()")
        try:
            images = method(chapter_id)
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Source could not load chapter images") from exc
        if not isinstance(images, list) or not all(isinstance(url, str) for url in images):
            raise HTTPException(status_code=502, detail="Source returned invalid chapter images")
        return {"provider": provider_name, "chapter_id": chapter_id, "images": images}
    finally:
        session = getattr(provider, "session", None)
        close = getattr(session, "close", None)
        if callable(close):
            close()


@app.post("/downloads", status_code=202)
def create_download_job(req: DownloadRequest, background_tasks: BackgroundTasks) -> dict[str, Any]:
    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "request": req.model_dump(),
    }
    background_tasks.add_task(_run_download_job, job_id, req)
    return JOBS[job_id]


@app.get("/downloads/{job_id}")
def get_download_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/files/{filename}")
def get_output_file(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    file_path = (DOWNLOADS_DIR / safe_name).resolve()
    if not file_path.is_relative_to(DOWNLOADS_DIR.resolve()) or not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path=file_path, filename=safe_name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

