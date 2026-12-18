"""从英文文本生成给人看的 IPA（espeak-ng，经 phonemizer）。"""

from __future__ import annotations

from pronounce.phonemes.connected import connected_reading
from pronounce.phonemes.lexicon import lexicon_readings
from pronounce.phonemes.style import apply_style, normalize_style


def _style_spans(ipa: str, *, lang: str, style: str) -> str:
    """按 espeak 已有的空格分段改写，避免把连读块再拆开。"""
    return " ".join(
        apply_style(span, lang=lang, style=style)
        for span in ipa.split(" ")
        if span
    )


def ipa_for_text(text: str, lang: str = "en-us", style: str | None = None) -> dict:
    """把 *text* 转成词典 IPA：一整串，外加按词分行。

    ``ipa`` 保留 espeak 整句自己的词界，连读块不拆开：
    ``in the night`` → ``ɪnðə nˈaɪt``。
    ``words`` 仍按 ``text.split()`` 一行，音素是整句对齐回去的结果，给打分用。
    保留重音符号；这是给人读的，不是打分器那套折叠后的音素清单。
    ``style`` 为 ``none``（默认）时与 espeak 字符串一致；``dj44`` / ``dj48``
    只对 en-us / en-gb / en-gb-x-rp 做展示改写，且按 espeak 的空格分段。
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("empty text")
    st = normalize_style(style)
    tokens = text.split()
    display, groups = connected_reading(text, lang, with_stress=True)
    words = []
    for tok, phones in zip(tokens, groups):
        raw = "".join(phones)
        words.append({"word": tok, "ipa": apply_style(raw, lang=lang, style=st)})
    ipa = display if st == "none" else _style_spans(display, lang=lang, style=st)
    readings = lexicon_readings(text, lang, style=st) if len(tokens) == 1 else []
    return {"ipa": ipa, "words": words, "readings": readings}
