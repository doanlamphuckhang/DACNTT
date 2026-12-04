"""Bundle bootstrap helpers: checksums, safe extraction and the manifest check of the Colab bundle.

Standard library only and free of other dacntt imports: the notebooks execute this file straight from the bundle
ZIP before the project is on sys.path (colab/build/make_notebook.py, MOUNT_CELL).
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
from typing import Any
import zipfile


def digest(path: str | Path) -> str:
    """SHA-256 of a file, read in blocks of 1 MiB."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def safe_relative(name: str) -> PurePosixPath:
    """A portable relative POSIX path; absolute paths, drive letters, backslashes and '..' are refused."""
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise ValueError(f'Invalid portable path: {name!r}')
    part = PurePosixPath(name)
    if part.is_absolute() or any(p in {'', '.', '..'} for p in name.split('/')):
        raise ValueError(f'Unsafe path: {name!r}')
    return part


def safe_extract(archive: str | Path, destination: str | Path, max_bytes: int = 128 * 1024**2) -> Path:
    """Extract into a fresh directory only; no links, traversal or oversized ZIPs."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'Preserve existing directory: {destination}')
    with zipfile.ZipFile(archive) as z:
        seen, total = set(), 0
        for info in z.infolist():
            # zipfile rewrites backslashes on Windows, so the stored name is checked as well.
            safe_relative(info.orig_filename.rstrip('/') if info.is_dir() else info.orig_filename)
            name = info.filename.rstrip('/') if info.is_dir() else info.filename
            safe_relative(name)
            if name.casefold() in seen:
                raise ValueError('Duplicate ZIP path')
            seen.add(name.casefold())
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('ZIP symlink refused')
            total += info.file_size
        if total > max_bytes or len(seen) > 2000:
            raise ValueError('ZIP exceeds the research bundle size/file limit')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination.parent).free < total + 256 * 1024**2:
            raise RuntimeError('Not enough disk space to extract')
        destination.mkdir()
        for info in z.infolist():
            target = destination / info.filename
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
    return destination


def verify_bundle(root: str | Path) -> dict[str, Any]:
    """The bundle manifest, after every listed file is checked for size, SHA-256 and a path inside `root`."""
    root = Path(root).resolve()
    manifest = read_json(root / 'bundle_manifest.json')
    if manifest.get('schema') != 2:
        raise ValueError('Unknown bundle schema')
    for name, ref in manifest['files'].items():
        safe_relative(name)
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Bundle path escapes root')
        if path.stat().st_size != ref['bytes'] or digest(path) != ref['sha256']:
            raise ValueError(f'Bundle changed: {name}')
    return manifest


def check_runtime_imports(root: str | Path, manifest: Mapping[str, Any], expected_version: str) -> None:
    """Refuse a different release or cached project modules before loading models in Colab."""
    root = Path(root).resolve()
    if manifest.get('gate_version') != expected_version:
        raise RuntimeError('Gói mã nguồn không khớp notebook. Dùng DACNTT.zip và notebook của cùng một lần dựng rồi chạy lại.')
    stale = []
    for name in manifest['files']:
        path = Path(name)
        if path.suffix != '.py' or not path.parts:
            continue
        if path.parts[0] == 'src' and len(path.parts) >= 2:
            rel = path.relative_to('src').with_suffix('')
            parts = rel.parts[:-1] if rel.name == '__init__' else rel.parts
            mod_name = '.'.join(parts)
        elif path.parts[0] == 'colab':
            rel = path.with_suffix('')
            parts = rel.parts[:-1] if rel.name == '__init__' else rel.parts
            mod_name = '.'.join(parts) if len(path.parts) > 2 or rel.name == '__init__' else path.stem
        else:
            continue
        module = sys.modules.get(mod_name)
        if module is not None:
            loaded = getattr(module, '__file__', None)
            if not loaded or Path(loaded).resolve() != root / path:
                stale.append(mod_name)
    if stale:
        raise RuntimeError('Colab còn giữ module từ gói khác: ' + ', '.join(sorted(stale))
                           + '. Chọn Runtime > Restart session rồi Run all.')
