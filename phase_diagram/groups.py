"""Phase-diagram group records, kept next to the machine-API attempt ledger.

A group is one phase diagram: its source BMD run, the Materials Project query
and selection, and its members (one static each). Records live at
``BMD_API_STATE_DIR/phase_diagram/groups/<uuid>.json`` with the ledger's rules:
the same private state root, the same ``ledger.lock``, atomic create and
atomic replace. POWER's attempt-state files remain the authority on each job.
"""

from __future__ import annotations

import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

GROUP_SCHEMA = "bmd_compute.phase_diagram.group"
GROUP_SCHEMA_VERSION = 1
MAX_GROUP_BYTES = 8 * 1024 * 1024
PRINCIPAL = "browser:phase_diagram"


class GroupStoreUnavailable(RuntimeError):
    """The state root is not configured or not usable."""


def canonical_group_id(value: str) -> str | None:
    try:
        parsed = uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        return None
    return str(parsed) if str(parsed) == str(value).lower() else None


class GroupStore:
    def __init__(self, root: Path):
        self.root = root
        self.groups_dir = root / "phase_diagram" / "groups"

    @classmethod
    def from_environment(cls, environ=None) -> "GroupStore":
        from compute_api.ledger import AttemptLedger, LedgerUnavailable

        try:
            root = AttemptLedger.state_root_from_environment(environ)
        except LedgerUnavailable:
            raise GroupStoreUnavailable("not configured") from None
        store = cls(root)
        try:
            store.groups_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError:
            raise GroupStoreUnavailable("cannot create groups directory") from None
        return store

    @contextmanager
    def locked(self) -> Iterator[None]:
        from compute_api.ledger import AttemptLedger, LedgerUnavailable

        try:
            with AttemptLedger(self.root).locked():
                yield
        except LedgerUnavailable:
            raise GroupStoreUnavailable("locking unavailable") from None

    def _path(self, group_id: str) -> Path:
        if canonical_group_id(group_id) is None:
            raise ValueError("group id must be a canonical UUID")
        return self.groups_dir / f"{group_id}.json"

    def read(self, group_id: str) -> dict[str, Any] | None:
        if canonical_group_id(group_id) is None:
            return None
        try:
            raw = self._path(group_id).read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            raise GroupStoreUnavailable("unreadable record") from None
        # bmd-criterion: none - size limit on BMD's own record or request file; judges no VASP result
        if len(raw) > MAX_GROUP_BYTES:
            raise GroupStoreUnavailable("record too large")
        try:
            record = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise GroupStoreUnavailable("malformed record") from None
        if (
            # bmd-criterion: none - BMD's own record format check: refuses a malformed BMD file, judges no VASP result
            not isinstance(record, dict)
            or record.get("schema") != GROUP_SCHEMA
            or record.get("schema_version") != GROUP_SCHEMA_VERSION
            or record.get("group_id") != group_id
        ):
            raise GroupStoreUnavailable("unexpected record")
        return record

    def create(self, record: dict[str, Any]) -> bool:
        path = self._path(record["group_id"])
        data = _encode(record)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return False
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            try:
                path.unlink()
            except OSError:
                pass
            raise
        return True

    def replace(self, record: dict[str, Any]) -> None:
        """Atomically replace a record. Call while holding ``locked()``."""

        path = self._path(record["group_id"])
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(_encode(record))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            try:
                temporary.unlink()
            except OSError:
                pass
            raise

    def update(self, group_id: str, mutate) -> dict[str, Any]:
        with self.locked():
            record = self.read(group_id)
            if record is None:
                raise GroupStoreUnavailable("missing record")
            mutate(record)
            self.replace(record)
            return record

    def records(self) -> list[dict[str, Any]]:
        records = []
        for path in sorted(self.groups_dir.glob("*.json")):
            group_id = path.stem
            if canonical_group_id(group_id) is None:
                continue
            try:
                record = self.read(group_id)
            except GroupStoreUnavailable:
                continue
            if record is not None:
                records.append(record)
        return records


def _encode(record: dict[str, Any]) -> bytes:
    data = json.dumps(record, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    # bmd-criterion: none - size limit on BMD's own record or request file; judges no VASP result
    if len(data) > MAX_GROUP_BYTES:
        raise GroupStoreUnavailable("record too large")
    return data


__all__ = [
    "GROUP_SCHEMA",
    "GROUP_SCHEMA_VERSION",
    "GroupStore",
    "GroupStoreUnavailable",
    "PRINCIPAL",
    "canonical_group_id",
]
