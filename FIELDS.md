# Pronounce CLI JSON fields

Stdout is one JSON object per invocation.

- `score`: envelope below. Failure: `{"ok": false, "engine": "...", "error": "..."}`.
- `tts` / `phonemes`: see [TTS and IPA](#tts-and-ipa). Failure: `{"ok": false, "error": "..."}`.

## HTTP serve

`pronounce serve` binds loopback (`127.0.0.1` / `localhost` / `::1`, default port `8787`). JSON bodies match the CLI objects for `tts`, `phonemes`, and `score` (phoneme or acoustic). Isolated-phone TTS extras are in this section. CLI `tts --ipa` and `score phoneme --ipa` call the same helpers.

`serve` itself does not print a success JSON object; the HTTP response body is the contract. Bind failure: `{"ok": false, "command": "serve", "error": "..."}` on stdout, exit 1.

| Method | Path | Notes |
|--------|------|-------|
| `GET` | `/health` | `{"ok": true, "engine": "phoneme+acoustic", "tts": "kokoro"}` (Kokoro is the warmed sentence engine; isolated phones still use espeak-ng) |
| `POST` | `/tts` | Same as CLI `tts`. Optional `speed` (default `1`; ignored when `"ipa"` is set). `"ipa"` = CLI `--ipa` |
| `POST` | `/phonemes` | Same as CLI `phonemes` |
| `POST` | `/score` | Phoneme (default) or acoustic via `"engine"`. `ref_wav` required for both (HTTP never auto-synthesizes ref) |

Not exposed: `tts-zh`, `--calibration`. Unknown path: `404` `{"ok": false, "error": "not found"}`. Invalid/missing JSON body: `400` `{"ok": false, "error": "invalid json"}`. Handler errors: `400` (`FileNotFoundError` / `ValueError`) or `500`, still `{"ok": false, "error": "..."}` plus `engine` or `command`.

### Request bodies

`POST /tts`:

| Field | Required | Meaning |
|-------|----------|---------|
| `out` | if no `play` | Output wav path. Empty/null/omit = no file |
| `play` | if no `out` | JSON `true` = play from the serve process (blocks until done). Omit/`false` = don’t play |
| `text` | if no `ipa` | Sentence for Kokoro |
| `ipa` | if no `text` | One Unicode IPA phone (e.g. `"ɪ"`). Speaks with espeak-ng, not Kokoro. Same as CLI `--ipa` |
| `voice` | no | Kokoro voice (default `af_heart`). Ignored when `ipa` is set |
| `lang` | no | `en-us` / `en-gb` / `en-gb-x-rp`. Default `en-gb` when `ipa` is set, else `en-us` |
| `speed` | no | Playback tempo, default `1`. Ignored when `ipa` is set (isolated-phone TTS is always native rate) |

At least one of non-empty `out` or `play: true`.

`POST /score`:

| Field | Required | Meaning |
|-------|----------|---------|
| `engine` | no | `"phoneme"` (default) or `"acoustic"` |
| `text` | if no `ipa` | Target phrase. Required for acoustic; for phoneme optional when `ipa` is set (label such as `"/ɪ/"`) |
| `ipa` | if no `text` | Phoneme engine only. When set, expected phones are this IPA (after normalize); G2P from `text` is skipped. Same as CLI `--ipa`. Rejected when `engine` is `"acoustic"` |
| `user_wav` | yes | User take |
| `ref_wav` | yes | Reference wav (required for both engines; HTTP never auto-synthesizes ref) |
| `lang` | no | Default `en-us` (`en-us` / `en-gb` / `en-gb-x-rp`) |
| `style` | no | Phoneme engine only. Display rewrite for `ipa_words`: `none` / `dj44` / `dj48`. Default `none`. Rejected when `engine` is `"acoustic"`. See [Display style](#display-style-style) |
| `device` | no | Default `cpu` |

`POST /phonemes`: `{ "text", "lang"?, "style"? }` — same as CLI `phonemes`.

### Isolated-phone TTS response

Same keys as CLI [`tts`](#tts), with:

| Field | Difference |
|-------|------------|
| `voice` | `"espeak"` |
| `ipa` | Echo of the request phone |
| `text` | Request `text`, or `"/{ipa}/"` if `text` was omitted |
| `sample_rate` / `native_rate` | espeak-ng rate (`22050`), not Kokoro `24000` |
| `speed` | Always `1.0` (no tape-slow) |

```json
{
  "ok": true,
  "command": "tts",
  "text": "/ɪ/",
  "voice": "espeak",
  "lang": "en-gb",
  "out": "/abs/path/ih-en-gb.wav",
  "played": false,
  "speed": 1.0,
  "sample_rate": 22050,
  "native_rate": 22050,
  "ipa": "ɪ"
}
```

## Always present (success)

| Field | Type | When empty | Meaning |
|-------|------|------------|---------|
| `ok` | bool | never | `true` on success |
| `engine` | `"phoneme"` \| `"acoustic"` | never | Which engine ran |
| `text` | string | never | `--text` value |
| `user_wav` | string | never | Absolute `--user` path |
| `ref_wav` | string \| null | `null` when `--ref` omitted | Absolute `--ref` path |
| `style` | string | omitted when flag not passed | Phoneme engine only: `none` / `dj44` / `dj48`. Echoed when CLI `--style` or HTTP `"style"` is present (including explicit `none`); omitted when the flag is omitted. See [Display style](#display-style-style) |
| `score` | number | never | 0–100 overall pronunciation score |
| `passed` | bool | never | Engine pass/fail |
| `scored` | bool | never | Always `true` for phoneme/acoustic |
| `transcription` | string | `""` if ASR produced nothing | What the recognizer heard |
| `feedback` | string | `""` when no summary | Short English summary |
| `word_errors` | array | `[]` when no mispronounced words | Per-word error records (engine-specific; see below) |
| `words_with_errors` | string[] | `[]` when none marked bad | Words marked bad |
| `word_diff` | object[] | `[]` when recognition matches the target | GUI-style expected/heard diffs |
| `reference_words` | object[] | `[]` when none | Per target-phrase word tags |
| `recognized_units` | object[] | `[]` when none | Heard units (phones or words) |
| `prosody` | object | `ref_*` are `[]` without `--ref` | Pitch/energy contours for charts (see below). Not part of the score |
| `phoneme` | object | `{}` when engine is acoustic | Phoneme-engine diagnostics |
| `acoustic` | object | `{}` when engine is phoneme | Acoustic-engine diagnostics |

## Nested shapes

### `word_errors` (phoneme)

Each bad word:

```json
{
  "word": "bandwidth",
  "expected": ["b", "æ", "n", "d", "w", "ɪ", "d", "θ"],
  "heard": ["b", "æ", "n", "d", "w", "ɪ", "t"],
  "level": "bad",
  "distance": 0.42
}
```

- `word` — whitespace token from the target phrase
- `expected` / `heard` — phone lists for that word. `expected` is the connected-speech alignment for that token, then folded, not the word's citation form
- `level` — severity (`"bad"` for entries in this list)
- `distance` — word-local phone distance

### `word_errors` (acoustic)

Per mispronounced target word from phoneme-alignment diagnostics (`differences["errors"]` in the acoustic engine). Not the same as `word_diff`.

Missing word (nothing aligned in the transcription):

```json
{ "position": 0, "expected": "time", "actual": "", "word": "time" }
```

Mispronounced word (phoneme edit distance over tolerance):

```json
{
  "position": 12,
  "expected": "taɪm",
  "actual": "taɪmz",
  "word": "time",
  "actual_word": "times"
}
```

- `position` — start index of the word in the expected-phoneme sequence
- `expected` — expected word text when missing; expected phoneme string when mispronounced
- `actual` — `""` when missing; actual phoneme string when mispronounced
- `word` — expected word text
- `actual_word` — optional; reconstructed heard word text when the word was present but wrong

### `word_diff`

Acoustic: one `{"expected", "heard"}` pair per diverging ASR word segment (substitution / deletion / insertion).
Phoneme: often `{"expected": "<word>"}` for each word in `words_with_errors`.

### `reference_words`

One `{"word", "correct"}` (and engine-specific extras as produced) per target-phrase word, in order.

### `recognized_units`

Each `{"unit", "correct"}`. Units are **words** for acoustic and **phonemes** for phoneme.

### `prosody`

Pitch and loudness time series so a UI can draw intonation and energy. They do **not** feed `score` / `passed`. Scoring engines leave `prosody` empty; the CLI fills it from the same 16 kHz mono waveforms used for scoring, after leading/trailing silence trim (`top_db=30`).

A successful `score` run always has these four keys. Lists are truncated in the examples; a real take is one sample per STFT hop (librosa default 512 samples at 16 kHz ≈ 32 ms).

Phoneme without `--ref` (user contours only):

```json
{
  "f0": [0.0, 118.4, 132.1, 125.0, 110.2],
  "energy": [12.4, 88.0, 140.2, 95.1, 40.0],
  "ref_f0": [],
  "ref_energy": []
}
```

With a reference wav (passed `--ref`, or acoustic auto-TTS when `--ref` is omitted):

```json
{
  "f0": [120.1, 135.8, 128.0, 122.4],
  "energy": [40.0, 180.2, 90.5, 55.0],
  "ref_f0": [180.4, 175.2, 160.0, 155.8],
  "ref_energy": [30.0, 200.1, 85.4, 48.2]
}
```

| Key | Type | Unit | When empty |
|-----|------|------|------------|
| `f0` | number[] | Hz | never on success; may be all `0` if the take is unvoiced |
| `energy` | number[] | display 0–250 | never on success |
| `ref_f0` | number[] | Hz | `[]` when there is no reference wav (phoneme, no `--ref`) |
| `ref_energy` | number[] | display 0–250 | `[]` when there is no reference wav (phoneme, no `--ref`) |

Acoustic without `--ref` still fills `ref_f0` / `ref_energy`: Kokoro synthesizes a native-speed reference and sets `ref_generated` to `true`.

How the series are built:

- **`f0` / `ref_f0`** — `librosa.pyin` with `fmin=50`, `fmax=450`. Unvoiced frames are 0, then linearly interpolated across neighboring voiced frames so the line is continuous. A fully unvoiced clip stays all zeros.
- **`energy` / `ref_energy`** — frame RMS, then `MinMaxScaler` to `[0, 250]` **per clip**. User and reference energy are not on a shared absolute scale; compare shape, not numeric values.
- User vs reference lists are usually **different lengths** (each wav is trimmed on its own). Overlay by normalizing each series onto 0–1 time; do not zip by index. `f0` and `energy` of the *same* clip are usually similar length, not guaranteed equal.

### `weak_phonemes` (inside `phoneme`)

Each `{"phoneme", "severity", "count"}` — worst reference phones, most-to-least severe. Empty for acoustic (`phoneme` is `{}`).

### `ipa_words` (inside `phoneme`)

Per whitespace token, word-local phone alignment for the IPA diagnosis panel. `expected` is the sentence pronunciation aligned back onto that token (same helper as `phonemes`), not the citation form of the word alone. `the apple` expects `ð ɪ` on `the`. espeak's own word boundaries are not the row boundaries.

| Key | Type | Notes |
|-----|------|-------|
| `word` | string | Token text |
| `expected` | string[] | Reference phones (parallel to `heard` / `ok`) |
| `heard` | string[] | Recognized phones |
| `ok` | bool[] | Per-phone match flags |
| `start_sec` | number \| null | Start into prepared user waveform, or null when untimed |
| `end_sec` | number \| null | End into prepared user waveform, or null when untimed |

With `--style none` (default), `expected` uses pre-fold reference symbols and `heard` uses folded recognizer phones (same as today). With `dj44` / `dj48`, `expected` and `heard` are rewritten for display via the same pipeline as `phonemes`; `ok` stays from alignment on folded phones (adjacent display phones merge in lockstep under `dj48`). Alignment, `_PHONE_FOLD`, distance, and `score` are unchanged — see [Display style](#display-style-style).

Acoustic leaves `ipa_words` unused (`phoneme` is `{}`).

## `phoneme` object

Empty `{}` when `engine` is `acoustic`. Otherwise:

| Field | Type | When empty |
|-------|------|------------|
| `bucket` | int | `-1` if engine does not bucketize |
| `user_percent` | number | `0.0` when unused |
| `grade` | string | `""` when ungraded |
| `grade_value` | number | `-1.0` when ungraded |
| `expected_phonemes` | string[] | `[]` |
| `transcribed_phonemes` | string[] | `[]` |
| `weak_phonemes` | object[] | `[]` |
| `ipa_words` | object[] | `[]` |
| `per_phone_distance` | number | `0.0` |
| `bad_baseline` | number | `0.0` |
| `phoneme_score` | number | `0.0` |
| `recall` | number | `0.0` |
| `good_anchor` | number | `0.0` |

## `acoustic` object

Empty `{}` when `engine` is `phoneme`. Otherwise:

| Field | Type | When empty |
|-------|------|------------|
| `acoustic_distance` | int | `0` |
| `acoustic_per_step` | number | `0.0` |
| `acoustic_baseline` | number | `0.0` |

## Failure

```json
{ "ok": false, "engine": "acoustic", "error": "the acoustic engine requires --ref" }
```

`error` is a human-readable string (model path under `llm/wav2vec2/`, missing files, exception message). No traceback on stdout.

## Example: phoneme

```json
{
  "ok": true,
  "engine": "phoneme",
  "text": "I don't have the bandwidth.",
  "user_wav": "/abs/path/take.wav",
  "ref_wav": null,
  "score": 82.4,
  "passed": true,
  "scored": true,
  "transcription": "aɪ doʊnt hæv ðə bændwɪt",
  "feedback": "Good overall; watch the final /θ/ in bandwidth.",
  "word_errors": [
    {
      "word": "bandwidth",
      "expected": ["b", "æ", "n", "d", "w", "ɪ", "d", "θ"],
      "heard": ["b", "æ", "n", "d", "w", "ɪ", "t"],
      "level": "bad",
      "distance": 0.42
    }
  ],
  "words_with_errors": ["bandwidth"],
  "word_diff": [{"expected": "bandwidth"}],
  "reference_words": [
    {"word": "I", "correct": true},
    {"word": "don't", "correct": true},
    {"word": "have", "correct": true},
    {"word": "the", "correct": true},
    {"word": "bandwidth.", "correct": false}
  ],
  "recognized_units": [
    {"unit": "aɪ", "correct": true},
    {"unit": "t", "correct": false}
  ],
  "prosody": {
    "f0": [0.0, 118.4, 132.1, 125.0, 110.2],
    "energy": [12.4, 88.0, 140.2, 95.1, 40.0],
    "ref_f0": [],
    "ref_energy": []
  },
  "phoneme": {
    "bucket": 4,
    "user_percent": 85.0,
    "grade": "4",
    "grade_value": 4.0,
    "expected_phonemes": ["aɪ", "d", "oʊ", "n", "t"],
    "transcribed_phonemes": ["aɪ", "d", "oʊ", "n", "t"],
    "weak_phonemes": [{"phoneme": "θ", "severity": 0.9, "count": 1}],
    "ipa_words": [
      {
        "word": "bandwidth",
        "expected": ["b", "æ", "n", "d", "w", "ɪ", "d", "θ"],
        "heard": ["b", "æ", "n", "d", "w", "ɪ", "t"],
        "ok": [true, true, true, true, true, true, false, false],
        "start_sec": 1.2,
        "end_sec": 1.8
      }
    ],
    "per_phone_distance": 0.31,
    "bad_baseline": 1.2,
    "phoneme_score": 78.0,
    "recall": 0.91,
    "good_anchor": 0.18
  },
  "acoustic": {}
}
```

## Example: acoustic

```json
{
  "ok": true,
  "engine": "acoustic",
  "text": "I don't have the bandwidth.",
  "user_wav": "/abs/path/take.wav",
  "ref_wav": "/abs/path/ref.wav",
  "score": 74.0,
  "passed": true,
  "scored": true,
  "transcription": "i don't have the bandwidth",
  "feedback": "Close; word 'bandwidth' diverged.",
  "word_errors": [
    {
      "position": 18,
      "expected": "bændwɪdθ",
      "actual": "bændwɪt",
      "word": "bandwidth",
      "actual_word": "bandwith"
    }
  ],
  "words_with_errors": ["bandwidth"],
  "word_diff": [{"expected": "bandwidth", "heard": "bandwith"}],
  "reference_words": [
    {"word": "i", "correct": true},
    {"word": "don't", "correct": true},
    {"word": "have", "correct": true},
    {"word": "the", "correct": true},
    {"word": "bandwidth", "correct": false}
  ],
  "recognized_units": [
    {"unit": "i", "correct": true},
    {"unit": "don't", "correct": true},
    {"unit": "have", "correct": true},
    {"unit": "the", "correct": true},
    {"unit": "bandwith", "correct": false}
  ],
  "prosody": {
    "f0": [120.1, 135.8, 128.0, 122.4],
    "energy": [40.0, 180.2, 90.5, 55.0],
    "ref_f0": [180.4, 175.2, 160.0, 155.8],
    "ref_energy": [30.0, 200.1, 85.4, 48.2]
  },
  "phoneme": {},
  "acoustic": {
    "acoustic_distance": 12,
    "acoustic_per_step": 0.21,
    "acoustic_baseline": 0.55
  }
}
```

## TTS and IPA

These commands do not use the score envelope. Success still prints one JSON object.

Acoustic score without `--ref` synthesizes a native-speed Kokoro wav, sets `ref_wav` to that temp path, and sets `ref_generated` to `true`.

### `tts`

| Field | Type | Meaning |
|-------|------|---------|
| `ok` | bool | `true` |
| `command` | `"tts"` | Which subcommand ran |
| `text` | string | `--text` (word, sentence, or paragraph) |
| `voice` | string | `--voice` (default `af_heart`). Isolated-phone TTS: `"espeak"` |
| `lang` | string | `--lang` (`en-us` / `en-gb`). Isolated-phone TTS defaults to `en-gb` |
| `out` | string \| null | Absolute `--out` path, or `null` when no file was written |
| `played` | bool | `true` after in-process playback (`--play` / HTTP `"play": true`) |
| `speed` | number | Playback tempo (`1` = native; `0.8` = slower). Isolated-phone TTS: always `1.0` |
| `sample_rate` | number | Wav header rate (`native_rate * speed` for Kokoro) |
| `native_rate` | number | `24000` for Kokoro. Isolated-phone TTS: `22050` |
| `ipa` | string | Isolated-phone TTS only (`--ipa` / HTTP `"ipa"`); omitted for sentence `tts` |

`--speed` does not change the mouth timing of the model; it writes a lower sample rate so a normal player plays the file slower (same trick mimora uses for slow listen). Scoring reference audio is always synthesized at `speed=1`. Isolated-phone TTS does not apply `--speed`.

### `tts-zh`

Chinese TTS via MeloTTS. Separate subcommand from English `tts` (not `--lang zh`).

| Field | Type | Meaning |
|-------|------|---------|
| `ok` | bool | `true` |
| `command` | `"tts-zh"` | Which subcommand ran |
| `text` | string | `--text` |
| `speaker` | `"ZH"` | Only speaker in MeloTTS-Chinese |
| `lang` | `"zh"` | Always Chinese |
| `out` | string \| null | Absolute `--out` path, or `null` when no file was written |
| `played` | bool | `true` after in-process playback (`--play`) |
| `speed` | number | Playback tempo (`1` = native; `0.8` = slower) |
| `sample_rate` | number | Wav header rate (`native_rate * speed`) |
| `native_rate` | number | Always `44100` |

`--speed` is the same tape-slow as English `tts`. Synthesis itself is always native rate.

### `phonemes`

Dictionary IPA for people to read (espeak-ng, stress kept). One `words[]` row per whitespace token, so a paragraph stays aligned with the page.

`ipa` keeps espeak's own word spacing, so a connected span stays one chunk: `in the night` is `ɪnðə nˈaɪt`, not `ɪn ðə nˈaɪt`. `words[]` is still one row per whitespace token. The string inside each row is the sentence pronunciation aligned back onto that token (`the apple` → `ðɪ` on `the`), so scoring can split what the header shows joined. Each token is also phonemized alone and used only as an anchor, so an expanded number does not shift later rows. Phoneme-score `ipa_words[].expected` uses that same per-token alignment (then `_PHONE_FOLD`). Acoustic scoring does not.

| Field | Type | Meaning |
|-------|------|---------|
| `ok` | bool | `true` |
| `command` | `"phonemes"` | Which subcommand ran |
| `text` | string | `--text` |
| `lang` | string | `--lang` (`en-us` / `en-gb` / `en-gb-x-rp`) |
| `style` | string | `--style` (`none` / `dj44` / `dj48`; always echoed) |
| `ipa` | string | Whole-text IPA with espeak's own spaces (after style rewrite when not `none`). Connected spans stay together |
| `words` | object[] | `{"word", "ipa"}` per `text.split()` token. `ipa` is the sentence pronunciation aligned onto that token |

## Display style (`style`)

Optional **display rewrite** so espeak IPA can match China-textbook DJ symbols. Applies to `phonemes` and `score phoneme` (CLI + serve). Does **not** change G2P, alignment, `_PHONE_FOLD`, calibration, or grade formulas.

| Value | Meaning |
|-------|---------|
| `none` | No rewrite — raw espeak IPA (default when flag omitted) |
| `dj44` | Textbook glyph renames and splits, **without** `tr` / `dr` / `ts` / `dz` merges |
| `dj48` | Same as `dj44`, plus same-word cluster merges (`t+ɹ→tr`, `d+ɹ→dr`, `t+s→ts`, `d+z→dz`) |

`dj44` / `dj48` require `lang` in `en-us` / `en-gb` / `en-gb-x-rp`; other langs error (`ok: false`). `none` (or omitting the flag) on any lang is fine.

### Lang (G2P)

| `--lang` | espeak voice | Notes |
|----------|--------------|-------|
| `en-us` | `gmw/en-US` | Default for most commands |
| `en-gb` | `gmw/en` | General GB; not RP |
| `en-gb-x-rp` | `gmw/en-GB-x-rp` | RP lexical sets (e.g. BATH `ɑː`) from G2P |

### Per-lang style caveats

Three separate pipelines — US, GB, and RP rules are not mixed.

**`en-us`** (US-only maps; not applied on GB/RP):

- Flap **`ɾ→t`** (lossy; espeak US uses `ɾ` for underlying `/t/` — e.g. *city*; does not distinguish *latter* vs *ladder*).
- Rhotic splits to teaching **`V+r`** (`ɚ→ər`, `ɝ→ɜːr`, `ɑːɹ→ɑːr`, …).
- Keep GOAT **`oʊ`** (no map to `əʊ`); short CLOTH **`ɔ→ɔː`** (not already-long `ɔː` or CHOICE `ɔɪ`).
- Keeps US **`ɑː`** for LOT∪PALM; does not invent `ɒ`.

**`en-gb`** (GB-only; no US flap/rhotic/`oʊ`/`ɔ→ɔː`):

- TRAP **`a→æ`** (not PRICE `aɪ`, MOUTH `aʊ`, or PALM/START `ɑ`/`ɑː`).
- **`iə→ɪə`** and other GB glyph fixes.
- BATH often stays short (`a→æ`), **not** RP `ɑː`.

**`en-gb-x-rp`** (RP lexical sets from G2P, not copied US tables):

- **`iə→ɪə`** where needed; **no** TRAP `a→æ` (BATH `ɑː` comes from the RP voice).
- No US flap/rhotic/CLOTH-short maps.

All three share helpers: stress kept then **relocated** like oral textbook IPA (move `ˈ`/`ˌ` to before the syllable onset; strip stress on monosyllables); `ɐ→ə`; glyph renames (`ɡ→g`, `ɹ→r`, `ɛ→e`, …); cluster splits; unmappable symbols left raw.

### Score display vs `_PHONE_FOLD`

| Layer | Behavior |
|-------|----------|
| Alignment / grade | Unchanged — `_normalize_phones` / `_PHONE_FOLD` (e.g. `æ→a`, `ɾ→r`, `ɹ→r`) |
| `ipa_words.expected` / `heard` | Same `apply_style` as `phonemes` for request `lang`+`style`; expected uses pre-fold symbols so `æ` / `ɐ` are not lost before styling |
| `ipa_words.ok` | From folded alignment; under `dj48`, merged adjacent display phones merge `ok` in lockstep |
| `expected_phonemes` / `transcribed_phonemes` | Folded sequences as today (not styled) |
| `score` / `passed` | Unchanged when toggling `style` on the same take |
