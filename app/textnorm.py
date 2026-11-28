import random
import unicodedata

_PUNCT = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
    }
)

# NLLB has no piece for these letters, and its tokenizer recomposes letter +
# combining breve back into the missing capital. Each one borrows a letter that
# NLLB knows and the five languages never use.
_MODEL_IN = str.maketrans({"ƀ": "ɓ", "Ƀ": "Ɓ", "Ĕ": "Ë", "Ŏ": "Ő", "Ĭ": "Ï", "Ŭ": "Ü"})
_MODEL_OUT = str.maketrans({"ɓ": "ƀ", "Ɓ": "Ƀ", "Ë": "Ĕ", "Ő": "Ŏ", "Ï": "Ĭ", "Ü": "Ŭ"})

_COLLOQUIAL_SUBS: dict[str, tuple[str, ...]] = {
    "ơ\u0306": ("ơ", "ớ", "ở", "ờ"),
    "Ơ\u0306": ("Ơ", "Ớ", "Ở"),
    "ĭ": ("i", "í", "ì"),
    "Ĭ": ("I", "Í"),
    "ĕ": ("e", "é", "ê"),
    "Ĕ": ("E", "É"),
    "ŭ": ("u", "ú", "ù"),
    "Ŭ": ("U", "Ú"),
    "ă": ("a", "á", "à", "ă"),
    "Ă": ("A", "Á", "Ă"),
    "ô\u0306": ("ô", "ố", "ồ"),
}


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_PUNCT)
    return " ".join(text.split())


def to_model(text: str) -> str:
    return clean(text).translate(_MODEL_IN)


def from_model(text: str) -> str:
    return unicodedata.normalize("NFC", text.translate(_MODEL_OUT))


def colloquial_variant(text: str, lang: str, rng: random.Random | None = None) -> str:
    """Create a plausible colloquial Vietnamese-keyboard spelling of SIL Ede/Jarai input.

    Intended strictly for unidirectional source-side training augmentation (rad/jra -> vi)
    so the model generalizes when users type tonal accents instead of SIL breves.
    """
    if lang not in {"rad", "jra"}:
        return clean(text)
    gen = rng or random.Random(13)
    normalized = unicodedata.normalize("NFC", text)
    out = normalized
    for sil, alts in _COLLOQUIAL_SUBS.items():
        if sil in out:
            out = out.replace(sil, gen.choice(alts))
    if gen.random() < 0.15:
        out = out.replace("ƀ", "b").replace("Ƀ", "B")
    return clean(out)
