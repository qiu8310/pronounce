"""整句音素化，再按逐词锚点把音素挂回 text.split() 的每个词。

espeak 整句才会做 the/to 变读和跨词闪音，但它自己的词边界和页面上的词对不齐
（in the 合成一块、数字展开）。这里用每个词单独音素化的结果当锚，把整句音素
对齐回去：一词一组，组里是连读后的音。
"""

from __future__ import annotations

from pronounce.common.espeak import ensure_espeak

_STRESS = "ˈˌ"


def phone_key(phone: str) -> str:
    """对齐时忽略重音，重音只是贴在音素上的位置。"""
    return phone.lstrip(_STRESS)


def assign_sentence_phones(
    citation: list[list[str]],
    sentence: list[str],
) -> list[list[str]]:
    """把 *sentence* 音素按 *citation* 的词界切开。

    *citation* 一词一组，是孤立词音素。*sentence* 是整句音素（含连读替换）。
    返回与 *citation* 等长的组。整句多出来的音挂到前一个已对齐的词上；
    句首多出来的音挂到第一个词。
    """
    groups: list[list[str]] = [[] for _ in citation]
    if not citation:
        return groups

    cite_keys: list[str] = []
    cite_words: list[int] = []
    for wi, phones in enumerate(citation):
        for phone in phones:
            key = phone_key(phone)
            if not key:
                continue
            cite_keys.append(key)
            cite_words.append(wi)

    sent_orig: list[str] = []
    sent_keys: list[str] = []
    for phone in sentence:
        key = phone_key(phone)
        if not key:
            continue
        sent_orig.append(phone)
        sent_keys.append(key)

    if not cite_keys:
        if sent_orig:
            groups[0].extend(sent_orig)
        return groups

    n, m = len(cite_keys), len(sent_keys)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    # 0 对角（匹配或替换），1 删掉锚点音素，2 整句多出一个音素。
    op = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
        op[i][0] = 1
    for j in range(1, m + 1):
        cost[0][j] = j
        op[0][j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if cite_keys[i - 1] == sent_keys[j - 1] else 1
            choices = (
                (cost[i - 1][j - 1] + sub, 0),
                (cost[i - 1][j] + 1, 1),
                (cost[i][j - 1] + 1, 2),
            )
            best, which = choices[0]
            for alt, alt_which in choices[1:]:
                if alt < best:
                    best, which = alt, alt_which
            cost[i][j] = best
            op[i][j] = which

    placed: list[tuple[int, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        which = op[i][j]
        if i > 0 and j > 0 and which == 0:
            placed.append((cite_words[i - 1], sent_orig[j - 1]))
            i -= 1
            j -= 1
            continue
        if i > 0 and (j == 0 or which == 1):
            i -= 1
            continue
        wi = cite_words[i - 1] if i > 0 else cite_words[0]
        placed.append((wi, sent_orig[j - 1]))
        j -= 1

    for wi, phone in reversed(placed):
        groups[wi].append(phone)
    return groups


def _split_phones(ipa: str) -> list[str]:
    return [phone for phone in ipa.replace("|", " ").split() if phone]


def display_ipa(marked: str) -> str:
    """espeak 的 ``|`` 词界原样留成空格，界内音素连写。

    ``ɪ n ð ə|n ˈaɪ t`` → ``ɪnðə nˈaɪt``。给人看的整串用这个，
    不按 ``text.split()`` 再插空格。
    """
    chunks: list[str] = []
    for part in (marked or "").split("|"):
        phones = part.split()
        if phones:
            chunks.append("".join(phones))
    return " ".join(chunks)


def connected_reading(
    text: str,
    lang: str = "en-us",
    *,
    with_stress: bool = True,
) -> tuple[str, list[list[str]]]:
    """整句展示串，以及按 ``text.split()`` 切开的连读音素。

    展示串保留 espeak 自己的词界（``in the`` 合成 ``ɪnðə``）。
    第二项仍是一词一组，给打分和高亮用。
    """
    tokens = text.split()
    if not tokens:
        return "", []
    ensure_espeak()
    from phonemizer import phonemize
    from phonemizer.separator import Separator

    kwargs = {
        "language": lang,
        "backend": "espeak",
        "strip": True,
        "with_stress": with_stress,
        "preserve_punctuation": False,
    }
    sentence = phonemize(
        " ".join(tokens),
        separator=Separator(phone=" ", word="|", syllable=""),
        **kwargs,
    )
    if not isinstance(sentence, str):
        sentence = sentence[0] if sentence else ""
    cited = phonemize(
        tokens,
        separator=Separator(phone=" ", word="", syllable=""),
        **kwargs,
    )
    if isinstance(cited, str):
        cited = [cited]
    citation = [_split_phones(ipa or "") for ipa in cited]
    if len(citation) < len(tokens):
        citation.extend([] for _ in range(len(tokens) - len(citation)))
    citation = citation[: len(tokens)]
    groups = assign_sentence_phones(citation, _split_phones(sentence or ""))
    return display_ipa(sentence or ""), groups


def connected_word_phones(
    text: str,
    lang: str = "en-us",
    *,
    with_stress: bool = True,
) -> list[list[str]]:
    """一词一组的连读音素，组数与 ``text.split()`` 相同。"""
    _, groups = connected_reading(text, lang, with_stress=with_stress)
    return groups
