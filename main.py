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


# ---------------------------------------------------------------------------
# Edition-verified resolver: one request searches several providers in
# parallel, checks each candidate's year/creators against the catalogue entry
# and returns the chapter list of the first verified match. Lets callers on
# short serverless timeouts (Netlify ~10s) avoid many round-trips.
# ---------------------------------------------------------------------------
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from itertools import permutations

RESOLVE_DEFAULT_PROVIDERS = ["weebcentral", "mangakatana", "mangakakalot", "mangapill"]


class ResolveRequest(BaseModel):
    titles: list[str] = Field(..., min_length=1, max_length=8)
    year: int | None = None
    creators: list[str] = Field(default_factory=list, max_length=20)
    original_creators: list[str] = Field(default_factory=list, max_length=20)
    providers: list[str] | None = Field(default=None, max_length=10)
    budget_seconds: float = Field(default=8.0, ge=2.0, le=25.0)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).lower()
    return re.sub(r"[^\w]+|_", " ", s).strip()


def _person_forms(s: str) -> set[str]:
    parts = [p for p in _norm(s).split(" ") if p]
    if not parts:
        return set()
    if len(parts) > 4:
        return {"".join(parts)}
    return {"".join(p) for p in permutations(parts)}


def _same_person(a: str, b: str) -> bool:
    return bool(_person_forms(a) & _person_forms(b))


def _title_candidate(title: str, titles: list[str]) -> bool:
    base = _norm(re.sub(r"\s+\d{4}\s*$", "", re.sub(r"\s*\([^)]*\)\s*$", "", title)))
    full = _norm(title)
    return bool(base) and any(_norm(t) in (base, full) for t in titles)


def _is_volume(title: str) -> bool:
    return bool(re.search(r"\((?:volumes?|vol\.?)\)\s*$", title, re.I))


def _names(v: Any) -> list[str]:
    if isinstance(v, (list, tuple)):
        return [n for x in v for n in _names(x)]
    if isinstance(v, str):
        return [x.strip() for x in re.split(r"[,;]", v) if x.strip()]
    if isinstance(v, dict) and isinstance(v.get("name"), str):
        return _names(v["name"])
    return []


def _source_identity(info: Any, title: str) -> dict[str, Any]:
    info = info if isinstance(info, dict) else {}
    raw_year = str(info.get("year") or info.get("release_year") or info.get("released") or "")
    m = re.search(r"\b((?:19|20)\d{2})\b", raw_year)
    return {
        "titles": [title, *_names(info.get("title")), *_names(info.get("alternative_titles"))],
        "year": int(m.group(1)) if m else None,
        "creators": [*_names(info.get("authors")), *_names(info.get("author")),
                     *_names(info.get("artists")), *_names(info.get("artist"))],
    }


def _matches(req: ResolveRequest, src: dict[str, Any]) -> bool:
    if not any(_title_candidate(t, req.titles) for t in src["titles"]):
        return False
    if any(_is_volume(t) for t in src["titles"]) and not any(_is_volume(t) for t in req.titles):
        return False
    if req.year is not None and src["year"] is not None and req.year != src["year"]:
        return False
    supplied = [n for n in src["creators"] if _norm(n)]
    if any(not any(_same_person(n, c) for c in req.creators) for n in supplied):
        return False
    distinctive = any(
        any(_same_person(n, c) for c in req.creators) and not any(_same_person(n, o) for o in req.original_creators)
        for n in supplied
    )
    return distinctive or (req.year is not None and src["year"] == req.year)


def _resolve_one(name: str, req: ResolveRequest, deadline: float) -> dict[str, Any] | None:
    provider = _image_provider(name)
    try:
        for query in dict.fromkeys(t for t in req.titles if re.search(r"[a-z0-9]", t, re.I)):
            if time.monotonic() > deadline:
                return None
            raw = _serialize_item(provider.search(query))
            hits = raw[0] if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], list) else raw
            for hit in hits or []:
                if time.monotonic() > deadline:
                    return None
                title, manga_id = str(hit.get("title", "")), str(hit.get("manga_id", ""))
                if not manga_id or not _title_candidate(title, req.titles):
                    continue
                info = _serialize_item(provider.get_manga_info(manga_id))
                if not _matches(req, _source_identity(info, title)):
                    continue
                chapters = _serialize_item(provider.get_chapters(manga_id))
                if chapters:
                    return {"provider": name, "manga_id": manga_id, "title": title,
                            "manga": info, "chapters": chapters}
        return None
    finally:
        close = getattr(getattr(provider, "session", None), "close", None)
        if callable(close):
            close()


@app.post("/resolve")
def resolve_manga(req: ResolveRequest) -> dict[str, Any]:
    """Return the first provider whose listing is verified to be this edition."""
    order = req.providers or RESOLVE_DEFAULT_PROVIDERS
    deadline = time.monotonic() + req.budget_seconds
    pool = ThreadPoolExecutor(max_workers=len(order))
    futures = {pool.submit(_resolve_one, n, req, deadline): n for n in order}
    results: dict[str, Any] = {}
    errors: list[str] = []
    try:
        pending = set(futures)
        while pending and time.monotonic() < deadline:
            done, pending = wait(pending, timeout=max(0.0, deadline - time.monotonic()), return_when=FIRST_COMPLETED)
            for f in done:
                try:
                    results[futures[f]] = f.result()
                except Exception:
                    errors.append(futures[f])
            # Respect priority: return the best-ranked finished hit once nothing
            # ranked above it is still running.
            for n in order:
                if n in results and results[n]:
                    return {"match": results[n], "errors": errors}
                if n not in results and n not in errors:
                    break
        return {"match": None, "errors": errors, "timed_out": bool(pending)}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


@app.get("/ping")
def ping() -> dict[str, str]:
    """Cheap keep-alive target."""
    return {"status": "awake"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
