"""Load API keys from environment variables or repo-root api.txt."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Optional

# Provider -> (env var, api.txt label aliases)
PROVIDER_ENV: Dict[str, tuple[str, ...]] = {
    "claude": ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "glm": ("GLM_API_KEY", "ZHIPU_API_KEY"),
    "qwen": ("QWEN_API_KEY", "DASHSCOPE_API_KEY"),
    "kimi": ("KIMI_API_KEY", "MOONSHOT_API_KEY"),
    "grok": ("GROK_API_KEY", "XAI_API_KEY"),
}

# Labels recognized in api.txt (case-insensitive, trailing colon optional)
_LABEL_ALIASES: Dict[str, str] = {
    "claude": "claude",
    "openai": "openai",
    "gpt": "openai",
    "gemini": "gemini",
    "google": "gemini",
    "glm": "glm",
    "zhipu": "glm",
    "qwen": "qwen",
    "dashscope": "qwen",
    "kimi": "kimi",
    "moonshot": "kimi",
    "grok": "grok",
    "xai": "grok",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _key_files() -> list[Path]:
    root = _repo_root()
    out: list[Path] = []
    for name in ("api.env", "api.txt"):
        p = root / name
        if p.is_file():
            out.append(p)
    return out


def _parse_api_txt(path: Path) -> Dict[str, str]:
    if not path.is_file():
        return {}

    out: Dict[str, str] = {}
    current: Optional[str] = None

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue

        label_match = re.match(r"^([A-Za-z0-9 _-]+)\s*:?\s*$", line)
        if label_match and not line.startswith("sk-") and not line.startswith("AIza"):
            label = label_match.group(1).strip().lower().replace(" ", "")
            provider = _LABEL_ALIASES.get(label)
            if provider:
                current = provider
                continue

        if current and len(line) > 8:
            out.setdefault(current, line)
            current = None

    return out


def load_api_key(provider: str, *, api_txt: Optional[Path] = None) -> str:
    """Return API key for provider or raise RuntimeError."""
    provider = provider.lower().strip()
    if provider not in PROVIDER_ENV:
        raise RuntimeError(f"Unknown provider: {provider}")

    for env_name in PROVIDER_ENV[provider]:
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val

    paths = [api_txt] if api_txt else _key_files()
    for path in paths:
        file_keys = _parse_api_txt(path)
        val = (file_keys.get(provider) or "").strip()
        if val:
            return val

    env_hint = " or ".join(PROVIDER_ENV[provider])
    hint_paths = ", ".join(str(p) for p in paths) or "api.env / api.txt"
    raise RuntimeError(
        f"No API key for '{provider}'. Set {env_hint} or add it to {hint_paths}"
    )


def load_all_api_keys(*, api_txt: Optional[Path] = None) -> Dict[str, str]:
    keys: Dict[str, str] = {}
    for provider in PROVIDER_ENV:
        try:
            keys[provider] = load_api_key(provider, api_txt=api_txt)
        except RuntimeError:
            pass
    return keys
