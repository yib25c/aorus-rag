"""設定檔載入。所有元件只透過這裡拿設定，實驗時用 overrides 覆寫單一參數。"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def _load(name: str, config_dir: Path) -> dict:
    with open(config_dir / name, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _parse_value(v: str) -> Any:
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """overrides 例：["retrieval.use_dense=false", "encoder.name=e5"]"""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, _, val = item.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val.strip())
    return cfg


@dataclass
class Settings:
    build: dict
    policy: dict
    aliases: dict
    synonyms: dict
    root: Path = ROOT

    def path(self, key: str) -> Path:
        return self.root / self.build["paths"][key]


def _normalize_synonyms(syn: dict) -> dict:
    """同義詞表必須和查詢經過同一套正規化：OpenCC s2twp 會把「藍牙」轉成「藍芽」、
    「顯卡」轉成「顯示卡」，不正規化的話使用者打原本的詞反而對不上。"""
    from .normalize import normalize_text
    return {group: {k: sorted({normalize_text(str(t)) for t in v}) for k, v in mapping.items()}
            for group, mapping in syn.items()}


def load_settings(overrides: list[str] | None = None, config_dir: Path | None = None) -> Settings:
    d = config_dir or CONFIG_DIR
    return Settings(
        build=apply_overrides(_load("build.yaml", d), overrides),
        policy=_load("policy.yaml", d),
        aliases=_load("aliases.yaml", d),
        synonyms=_normalize_synonyms(_load("synonyms.yaml", d)),
    )
