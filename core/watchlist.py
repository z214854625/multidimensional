"""自选股持久化（JSON 文件）"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WL_PATH = os.path.join(ROOT, "data", "watchlist.json")
os.makedirs(os.path.dirname(WL_PATH), exist_ok=True)


def _load() -> list:
    if not os.path.exists(WL_PATH):
        return []
    try:
        with open(WL_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []


def _save(items: list):
    with open(WL_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


def list_all() -> list:
    return _load()


def add(code: str, market: str, name: str = ""):
    code = (code or "").strip()
    items = _load()
    for it in items:
        if it.get("code") == code and it.get("market") == market:
            return
    items.append({"code": code, "market": market, "name": name})
    _save(items)


def remove(code: str, market: str):
    code = (code or "").strip()
    items = [it for it in _load()
             if not (it.get("code") == code and it.get("market") == market)]
    _save(items)
