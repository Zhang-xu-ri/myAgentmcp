from __future__ import annotations

import hashlib
import errno
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from myagent.errors import ConfigError
from myagent.user_config import user_config_directory


TRUST_FILENAME = "trusted-projects.json"


def trust_store_path() -> Path:
    return user_config_directory() / TRUST_FILENAME


def project_config_digest(project_root: str | Path) -> str | None:
    path = Path(project_root).resolve() / ".agent.toml"
    if not path.exists():
        return None
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ConfigError(f"Cannot read project configuration {path}: {exc}") from exc


def project_trust_status(
    project_root: str | Path,
    *,
    store_file: str | Path | None = None,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    digest = project_config_digest(root)
    if digest is None:
        return {
            "project_root": str(root),
            "config_path": str(root / ".agent.toml"),
            "config_exists": False,
            "config_sha256": None,
            "trusted": False,
            "recorded_sha256": None,
        }
    records = _load_trust_store(_selected_store(store_file))
    record = records.get(_project_key(root))
    recorded_digest = record.get("config_sha256") if isinstance(record, dict) else None
    return {
        "project_root": str(root),
        "config_path": str(root / ".agent.toml"),
        "config_exists": True,
        "config_sha256": digest,
        "trusted": recorded_digest == digest,
        "recorded_sha256": recorded_digest,
    }


def is_project_config_trusted(
    project_root: str | Path,
    *,
    store_file: str | Path | None = None,
) -> bool:
    return bool(project_trust_status(project_root, store_file=store_file)["trusted"])


def trust_project_config(
    project_root: str | Path,
    *,
    store_file: str | Path | None = None,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    digest = project_config_digest(root)
    if digest is None:
        raise ConfigError(f"No project configuration exists at {root / '.agent.toml'}")
    path = _selected_store(store_file)
    records = _load_trust_store(path)
    records[_project_key(root)] = {
        "project_root": str(root),
        "config_sha256": digest,
        "trusted_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_trust_store(path, records)
    return project_trust_status(root, store_file=path)


def revoke_project_trust(
    project_root: str | Path,
    *,
    store_file: str | Path | None = None,
) -> bool:
    root = Path(project_root).resolve()
    path = _selected_store(store_file)
    records = _load_trust_store(path)
    removed = records.pop(_project_key(root), None) is not None
    if removed:
        _write_trust_store(path, records)
    return removed


def _selected_store(store_file: str | Path | None) -> Path:
    return trust_store_path() if store_file is None else Path(store_file)


def _project_key(root: Path) -> str:
    return os.path.normcase(str(root))


def _load_trust_store(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Cannot load project trust store {path}: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise ConfigError(f"Unsupported project trust store format: {path}")
    projects = raw.get("projects")
    if not isinstance(projects, dict) or not all(
        isinstance(key, str) and isinstance(value, dict) for key, value in projects.items()
    ):
        raise ConfigError(f"Invalid project trust store: {path}")
    return projects


def _write_trust_store(path: Path, records: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(
        {"version": 1, "projects": records},
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(content)
            temporary = Path(handle.name)
        try:
            os.replace(temporary, path)
        except OSError as exc:
            # Some managed or encrypted Windows profile providers reject an
            # atomic rename even when both paths share the same parent. Keep
            # the previous trust store intact while using the same guarded
            # copy fallback as user-level configuration writes.
            if not _is_cross_device_error(exc):
                raise
            if path.is_symlink():
                raise OSError(f"Refusing cross-device fallback for symbolic link: {path}")
            if path.exists() and not path.is_file():
                raise OSError(f"Trust store target is not a regular file: {path}")
            backup_path: Path | None = None
            try:
                if path.exists():
                    with tempfile.NamedTemporaryFile(
                        "wb",
                        dir=path.parent,
                        prefix=f".{path.name}.backup-",
                        suffix=".tmp",
                        delete=False,
                    ) as backup:
                        backup_path = Path(backup.name)
                    shutil.copyfile(path, backup_path)
                try:
                    shutil.copyfile(temporary, path)
                except Exception:
                    if backup_path is not None and backup_path.exists():
                        shutil.copyfile(backup_path, path)
                    elif path.exists() and not path.is_symlink():
                        path.unlink()
                    raise
            finally:
                if backup_path is not None:
                    backup_path.unlink(missing_ok=True)
    except OSError as exc:
        raise ConfigError(f"Cannot write project trust store {path}: {exc}") from exc
    finally:
        if temporary is not None and temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def _is_cross_device_error(error: OSError) -> bool:
    return getattr(error, "winerror", None) == 17 or error.errno == errno.EXDEV
