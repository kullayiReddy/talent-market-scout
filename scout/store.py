"""Long-term memory backed by LangGraph's Store API.

Stores cross-run user preferences (such as preferred currency and work mode) under
namespace ("preferences", user_id), persisted to a local JSON file so preferences
survive across CLI invocations and server restarts.
"""
import json
import os
from pathlib import Path

from langgraph.store.memory import InMemoryStore


class PersistentMemoryStore(InMemoryStore):
    """InMemoryStore with lightweight JSON file persistence."""

    def __init__(self, path: str | Path | None = None):
        super().__init__()
        self._path = Path(path) if path else None
        if self._path and self._path.exists():
            try:
                records = json.loads(self._path.read_text(encoding="utf-8"))
                for rec in records:
                    super().put(tuple(rec["namespace"]), rec["key"], rec["value"])
            except Exception:
                pass

    def _save(self) -> None:
        if not self._path:
            return
        items = [{"namespace": list(item.namespace), "key": item.key, "value": item.value}
                 for item in self.search((), limit=1000)]
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    def put(self, namespace, key, value, index=None, *, ttl=None):
        super().put(namespace, key, value, index=index, ttl=ttl)
        self._save()

    def delete(self, namespace, key):
        super().delete(namespace, key)
        self._save()


def default_store():
    """Return a JSON-backed Store in normal runs, or an isolated InMemoryStore under pytest."""
    explicit = os.getenv("SCOUT_STORE_PATH")
    if explicit:
        return PersistentMemoryStore(explicit)
    if os.getenv("PYTEST_CURRENT_TEST"):
        return InMemoryStore()
    return PersistentMemoryStore(".scout_store.json")
