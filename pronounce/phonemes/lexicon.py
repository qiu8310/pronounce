"""Kokoro 金级词库里的多读法。不跑 spaCy，也不出声。

一个词在 ``us_gold`` / ``gb_gold`` 里可以按词性存好几条音素。
这里按音素合并，并把 Kokoro 字母换成给人看的 IPA。
句子、不在金级词库里的词、``en-gb-x-rp`` 返回空列表。
"""

from __future__ import annotations

import importlib.resources
import json
import re

from pronounce.phonemes.style import apply_style, normalize_style

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_LANGS = frozenset({"en-us", "en-gb"})

# Kokoro 词库里不是 IPA 的字母。对照来自金级词条：face/day、price/my、goat/go、mouth/now、choice/boy。
_LETTERS = {
    "en-us": str.maketrans({"A": "eɪ", "I": "aɪ", "O": "oʊ", "W": "aʊ", "Y": "ɔɪ", "ᵊ": "ə", "ᵻ": "ɪ"}),
    "en-gb": str.maketrans({"A": "eɪ", "I": "aɪ", "Q": "əʊ", "W": "aʊ", "Y": "ɔɪ", "ᵊ": "ə"}),
}

_ROLE_ORDER = (
    "DEFAULT",
    "NOUN",
    "VERB",
    "ADJ",
    "ADV",
    "VBP",
    "VBD",
    "VBN",
    "VBG",
    "None",
    "H",
)

# 金级词库只收了一条，词典里还有另一条常见读法。
# vehicle 的 h 按同词族 vehicular（vihˈɪkjələɹ）来写，Kokoro 才能照着读。
_EXTRA = {
    "en-us": {
        "vehicle": [("H", "vˈihɪkᵊl")],
    },
}

_golds: dict[str, dict] = {}


def _gold(lang: str) -> dict:
    cached = _golds.get(lang)
    if cached is not None:
        return cached
    name = "gb_gold.json" if lang == "en-gb" else "us_gold.json"
    root = importlib.resources.files("misaki.data")
    loaded = json.loads(root.joinpath(name).read_text(encoding="utf-8"))
    _golds[lang] = loaded
    return loaded


def _lookup(gold: dict, word: str):
    if word in gold:
        return gold[word]
    lower = word.lower()
    if lower in gold:
        return gold[lower]
    return None


def _role_key(role: str) -> tuple[int, str]:
    try:
        return (_ROLE_ORDER.index(role), role)
    except ValueError:
        return (len(_ROLE_ORDER), role)


def display_phonemes(phonemes: str, *, lang: str, style: str | None) -> str:
    """Kokoro 音素 → 请求的展示样式。``none`` 只展开字母，不做 DJ 改写。"""
    expanded = phonemes.translate(_LETTERS[lang])
    st = normalize_style(style)
    if st == "none":
        return expanded
    return apply_style(expanded, lang=lang, style=st)


def lexicon_readings(text: str, lang: str = "en-us", style: str | None = None) -> list[dict]:
    """单个词的读法。同一条音素只出现一次，``DEFAULT`` 在前。"""
    if lang not in _LANGS:
        return []
    raw = (text or "").strip().strip(".,!?;:\"“”'\"")
    if not raw or not _WORD.fullmatch(raw):
        return []
    entry = _lookup(_gold(lang), raw)
    if entry is None:
        return []

    grouped: dict[str, list[str]] = {}
    if isinstance(entry, str):
        pairs = [("DEFAULT", entry)]
    else:
        pairs = [(role, ps) for role, ps in entry.items() if ps]
        pairs.sort(key=lambda item: _role_key(item[0]))
    for role, phonemes in pairs:
        grouped.setdefault(phonemes, []).append(role)
    for role, phonemes in _EXTRA.get(lang, {}).get(raw.lower(), ()):
        if phonemes not in grouped:
            grouped.setdefault(phonemes, []).append(role)

    ordered = sorted(grouped.items(), key=lambda item: (0 if "DEFAULT" in item[1] else 1, item[0]))
    return [
        {
            "roles": roles,
            "phonemes": phonemes,
            "ipa": display_phonemes(phonemes, lang=lang, style=style),
        }
        for phonemes, roles in ordered
    ]
