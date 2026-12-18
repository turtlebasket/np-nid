"""Atlas catalog, cache/download resolution, and unified atlas loading.

The bundled plaintext catalog (``atlases.json``) tracks known atlas aliases,
filenames, SHA-256 digests, and download URLs.

Resolution priority for an atlas alias (e.g. ``"nwb_full"``):
1. Explicit filesystem path (if the string/Path exists on disk).
2. Explicit ``data_dir`` argument or ``NID_DATA_DIR`` environment override.
3. Local repository ``data/`` directory (used automatically during development).
4. OS cache directory (``default_data_dir()``).
5. Auto-download into ``default_data_dir()`` (or ``data_dir``) with SHA-256
   verification, unless ``download=False`` or ``NID_OFFLINE=1``.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .crf_id.atlas import CRFAtlas, is_crf_atlas_mat, load_crf_atlas_mat
from .stat_atlas.simulator import load_atlas, load_atlas_npz

Atlas = dict[str, Any] | CRFAtlas  # pyright: ignore[reportExplicitAny]
AtlasLocation = Literal["local", "cached", "remote"]

ENV_DATA_DIR = "NID_DATA_DIR"
ENV_ATLAS_BASE_URL = "NID_ATLAS_BASE_URL"
ENV_OFFLINE = "NID_OFFLINE"


@dataclass(frozen=True)
class AtlasSpec:
    """Metadata for a catalogued atlas tracked in ``atlases.json``."""

    alias: str
    filename: str
    sha256: str
    size_bytes: int
    format: str
    bodypart: str
    neurons: int
    color_channels: int
    url: str = ""
    source: str = ""
    description: str = ""


@dataclass(frozen=True)
class AtlasStatus:
    """Availability status of a catalogued atlas on this machine."""

    spec: AtlasSpec
    location: AtlasLocation
    path: Path | None


@dataclass(frozen=True)
class _CatalogData:
    default: str
    base_url: str
    atlases: dict[str, AtlasSpec]


@lru_cache(maxsize=1)
def _load_catalog() -> _CatalogData:
    raw_text = (
        importlib.resources.files(__package__ or "neuron_id")
        .joinpath("atlases.json")
        .read_text(encoding="utf-8")
    )
    payload = json.loads(raw_text)
    atlases: dict[str, AtlasSpec] = {}
    for alias, entry in payload["atlases"].items():
        atlases[alias] = AtlasSpec(
            alias=alias,
            filename=str(entry["filename"]),
            sha256=str(entry.get("sha256", "")),
            size_bytes=int(entry.get("size_bytes", 0)),
            format=str(entry.get("format", "stat_atlas")),
            bodypart=str(entry.get("bodypart", "head")),
            neurons=int(entry.get("neurons", 0)),
            color_channels=int(entry.get("color_channels", 0)),
            url=str(entry.get("url", "")),
            source=str(entry.get("source", "")),
            description=str(entry.get("description", "")),
        )
    return _CatalogData(
        default=str(payload["default"]),
        base_url=str(payload.get("base_url", "")),
        atlases=atlases,
    )


DEFAULT_ATLAS: str = _load_catalog().default


def _os_cache_dir() -> Path:
    """Return the OS-standard cache directory for downloaded atlases."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "neuron_id" / "atlases"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "neuron_id" / "atlases"
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) if local_app else Path.home() / "AppData" / "Local"
        return base / "neuron_id" / "atlases"
    return Path.home() / ".cache" / "neuron_id" / "atlases"


def default_data_dir() -> Path:
    """Return the atlas cache directory (``NID_DATA_DIR`` override, or OS cache dir)."""
    override = os.environ.get(ENV_DATA_DIR, "").strip()
    if override:
        return Path(override).expanduser()
    return _os_cache_dir()


def _repo_data_dir() -> Path | None:
    """Locate the repository ``data/`` directory during local development."""
    repo_root = Path(__file__).resolve().parents[2]
    # Only treat as a dev checkout when pyproject.toml sits alongside data/.
    candidate = repo_root / "data"
    if candidate.is_dir() and (repo_root / "pyproject.toml").is_file():
        return candidate
    return None


def _is_offline() -> bool:
    val = os.environ.get(ENV_OFFLINE, "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def list_atlases() -> tuple[AtlasSpec, ...]:
    """Return all catalogued atlases from ``atlases.json``."""
    return tuple(_load_catalog().atlases.values())


def get_atlas_spec(alias: str) -> AtlasSpec:
    """Look up a catalogued atlas by short alias (or filename)."""
    cat = _load_catalog()
    if alias in cat.atlases:
        return cat.atlases[alias]
    for spec in cat.atlases.values():
        if spec.filename == alias:
            return spec
    aliases = ", ".join(cat.atlases)
    raise KeyError(f"unknown atlas alias {alias!r}; available: {aliases}")


def _effective_download_url(spec: AtlasSpec, base_url: str | None = None) -> str:
    if spec.url:
        return spec.url
    base = (
        base_url
        if base_url is not None
        else os.environ.get(ENV_ATLAS_BASE_URL, "").strip() or _load_catalog().base_url
    )
    if not base:
        return ""
    return f"{base.rstrip('/')}/{spec.filename}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_atlas(
    spec: AtlasSpec,
    target_dir: Path,
    *,
    base_url: str | None = None,
) -> Path:
    url = _effective_download_url(spec, base_url=base_url)
    if not url:
        raise FileNotFoundError(
            f"atlas {spec.alias!r} ({spec.filename}) is not present locally and no "
            f"download URL is configured yet. Set {ENV_ATLAS_BASE_URL} or place "
            f"{spec.filename} in {target_dir} (or set {ENV_DATA_DIR})."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / spec.filename
    part_path = target_dir / f"{spec.filename}.part"

    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, part_path.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)

        if spec.sha256 and digest.hexdigest().lower() != spec.sha256.lower():
            raise ValueError(
                f"checksum mismatch downloading atlas {spec.alias!r} from {url}: "
                f"expected {spec.sha256}, got {digest.hexdigest()}"
            )
        os.replace(part_path, final_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    return final_path


def atlas_status(
    alias: str,
    *,
    data_dir: str | PathLike[str] | None = None,
) -> AtlasStatus:
    """Report whether a catalogued atlas is ``local`` (repo), ``cached``, or ``remote``."""
    spec = get_atlas_spec(alias)
    explicit_override = data_dir is not None or bool(os.environ.get(ENV_DATA_DIR, "").strip())
    cache_dir = Path(data_dir).expanduser() if data_dir is not None else default_data_dir()

    if explicit_override:
        cand = cache_dir / spec.filename
        if cand.is_file():
            return AtlasStatus(spec=spec, location="cached", path=cand)

    repo_dir = _repo_data_dir()
    if not explicit_override and repo_dir is not None:
        cand = repo_dir / spec.filename
        if cand.is_file():
            return AtlasStatus(spec=spec, location="local", path=cand)

    cand = cache_dir / spec.filename
    if cand.is_file():
        return AtlasStatus(spec=spec, location="cached", path=cand)

    return AtlasStatus(spec=spec, location="remote", path=None)


def fetch_atlas(
    alias: str,
    *,
    force: bool = False,
    data_dir: str | PathLike[str] | None = None,
    base_url: str | None = None,
) -> Path:
    """Download a catalogued atlas into the cache dir (or return it if already cached)."""
    spec = get_atlas_spec(alias)
    cache_dir = Path(data_dir).expanduser() if data_dir is not None else default_data_dir()
    target = cache_dir / spec.filename
    if (
        target.is_file()
        and not force
        and (not spec.sha256 or _sha256_file(target).lower() == spec.sha256.lower())
    ):
        return target
    if _is_offline():
        raise FileNotFoundError(
            f"atlas {spec.alias!r} is not cached in {cache_dir} and {ENV_OFFLINE} is set"
        )
    return _download_atlas(spec, cache_dir, base_url=base_url)


def resolve_atlas_path(
    atlas_spec: str | PathLike[str],
    *,
    download: bool = True,
    data_dir: str | PathLike[str] | None = None,
    base_url: str | None = None,
) -> Path:
    """Resolve an atlas alias (e.g. ``nwb_full``) or filesystem path to a local file.

    Automatically downloads catalogued atlases into ``default_data_dir()`` (or
    ``data_dir``) when absent locally and ``download=True``.
    """
    raw = str(atlas_spec)
    direct = Path(raw).expanduser()
    if direct.is_file():
        return direct

    try:
        spec = get_atlas_spec(raw)
    except KeyError:
        spec = None

    cache_dir = Path(data_dir).expanduser() if data_dir is not None else default_data_dir()
    repo_dir = _repo_data_dir()

    if spec is not None:
        status = atlas_status(spec.alias, data_dir=data_dir)
        if status.path is not None:
            return status.path
        if not download or _is_offline():
            raise FileNotFoundError(
                f"atlas {spec.alias!r} ({spec.filename}) not found locally in "
                f"{cache_dir} and auto-download is disabled"
            )
        return _download_atlas(spec, cache_dir, base_url=base_url)

    # Fallback: raw filename sitting directly in cache_dir or dev data/.
    for folder in (cache_dir, repo_dir):
        if folder is not None:
            cand = folder / raw
            if cand.is_file():
                return cand

    aliases = ", ".join(s.alias for s in list_atlases())
    raise FileNotFoundError(
        f"atlas {raw!r} not found (pass a path to a .npz/.mat file or one of: {aliases})"
    )


def describe_atlas(atlas: Atlas) -> dict[str, Any]:  # pyright: ignore[reportExplicitAny]
    """Extract a uniform summary dictionary from a loaded StatAtlas or CRFAtlas."""
    if isinstance(atlas, CRFAtlas):
        n_colors = atlas.mu_col.shape[1] if atlas.mu_col is not None else 0
        return {
            "format": "crf_atlas",
            "bodypart": atlas.bodypart,
            "neurons": len(atlas.names),
            "color_channels": n_colors,
            "source": atlas.source,
            "description": "",
        }
    mu = np.asarray(atlas["mu"])
    n_colors = max(0, int(mu.shape[1]) - 3) if mu.ndim == 2 else 0
    return {
        "format": "stat_atlas",
        "bodypart": str(atlas.get("bodypart", "head")),
        "neurons": len(atlas["names"]),
        "color_channels": n_colors,
        "source": str(atlas.get("source", "")),
        "description": str(atlas.get("description", "")),
    }


def load_any_atlas(
    path_or_alias: str | PathLike[str] = DEFAULT_ATLAS,
    bodypart: str = "head",
    *,
    download: bool = True,
    data_dir: str | PathLike[str] | None = None,
    base_url: str | None = None,
) -> Atlas:
    """Load an atlas by catalog alias (e.g. ``"nwb_full"``) or file path.

    Supports ``.npz`` (WormID/NWBelegans), StatAtlas ``.mat``, and native
    CRF_ID ``.mat`` files.
    """
    p = resolve_atlas_path(
        path_or_alias,
        download=download,
        data_dir=data_dir,
        base_url=base_url,
    )
    suffix = p.suffix.lower()
    if suffix == ".npz":
        return load_atlas_npz(p)
    if suffix == ".mat":
        if is_crf_atlas_mat(p):
            return load_crf_atlas_mat(p)
        return load_atlas(str(p), bodypart)
    raise ValueError(f"unsupported atlas format {p.suffix!r} for {p}")


__all__ = [
    "DEFAULT_ATLAS",
    "ENV_ATLAS_BASE_URL",
    "ENV_DATA_DIR",
    "ENV_OFFLINE",
    "Atlas",
    "AtlasLocation",
    "AtlasSpec",
    "AtlasStatus",
    "CRFAtlas",
    "atlas_status",
    "default_data_dir",
    "describe_atlas",
    "fetch_atlas",
    "get_atlas_spec",
    "list_atlases",
    "load_any_atlas",
    "load_atlas",
    "load_atlas_npz",
    "load_crf_atlas_mat",
    "resolve_atlas_path",
]
