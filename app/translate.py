import csv
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from app.catalog import ethnic_codes, language_by_code
from app.checkpoints import read_metadata
from app.detect import detect_language, is_cham_script
from app.nllb import NEW_TAGS, MultiNllbEngine, NllbEngine
from app.paths import (
    default_nllb_base,
    models_dir,
    public_pairs_path,
    reviewed_pairs_path,
)

_PARA_BREAK = re.compile(r"\n\s*\n+")
_EDGE_PUNCT = ".!?…,:;\"'()[]{}"


class RouteNotReady(Exception):
    def __init__(self, source: str, target: str) -> None:
        self.source = source
        self.target = target
        super().__init__(f"No reviewed translator for {source} -> {target}")


class UnknownLanguage(Exception):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _strip_edge_punct(text: str) -> str:
    return normalize(text).strip(_EDGE_PUNCT).strip()


def _clean_input(text: str) -> str:
    # Strip corpus reference annotations if a user swaps/pastes a corpus lookup card.
    stripped = re.sub(r"\((?:Đối chiếu|Việt):[^)]*\)", " ", text)
    if "•" in stripped:
        bullet_lines = [line.strip().lstrip("•").strip() for line in stripped.splitlines() if line.strip()]
        if bullet_lines:
            stripped = bullet_lines[0]
    paragraphs = []
    for block in _PARA_BREAK.split(stripped.strip()):
        normalized = " ".join(block.split())
        if normalized:
            paragraphs.append(normalized)
    return "\n\n".join(paragraphs)


@dataclass
class Glossary:
    pairs: dict[tuple[str, str], dict[str, str]] = field(default_factory=dict)

    def direct_pairs(self) -> set[tuple[str, str]]:
        return {pair for pair, table in self.pairs.items() if table}

    def translate(self, text: str, source: str, target: str) -> str | None:
        table = self.pairs.get((source, target), {})
        if not table:
            return None
        key = normalize(text)
        hit = table.get(key)
        if hit is not None:
            return hit
        stripped = _strip_edge_punct(key)
        return table.get(stripped) if stripped else None


def builtin_glossary() -> Glossary:
    return Glossary(
        {
            ("vi", "en"): {
                "xin chào": "Hello",
                "cảm ơn": "Thank you",
                "tạm biệt": "Goodbye",
            },
            ("en", "vi"): {
                "hello": "Xin chào",
                "thank you": "Cảm ơn",
                "goodbye": "Tạm biệt",
            },
        }
    )


def _add_pair(glossary: Glossary, source_lang: str, target_lang: str, source: str, target: str) -> None:
    source_lang = source_lang.strip()
    target_lang = target_lang.strip()
    source_text = source.strip()
    target_text = target.strip()
    if not source_lang or not target_lang or not source_text or not target_text:
        return
    pair = (source_lang, target_lang)
    table = glossary.pairs.setdefault(pair, {})
    norm_src = normalize(source_text)
    table[norm_src] = target_text
    stripped_src = _strip_edge_punct(norm_src)
    if stripped_src and stripped_src != norm_src:
        table.setdefault(stripped_src, target_text)
    # Exact-match glossaries are directional; mirror ethnic ↔ vi for lookup both ways.
    ethnic = set(ethnic_codes())
    if {source_lang, target_lang} & ethnic and "vi" in {source_lang, target_lang}:
        reverse = (target_lang, source_lang)
        rev_table = glossary.pairs.setdefault(reverse, {})
        norm_tgt = normalize(target_text)
        rev_table[norm_tgt] = source_text
        stripped_tgt = _strip_edge_punct(norm_tgt)
        if stripped_tgt and stripped_tgt != norm_tgt:
            rev_table.setdefault(stripped_tgt, source_text)


def _load_pairs_file(glossary: Glossary, path) -> None:
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            verified = (row.get("verified") or "").strip().lower()
            if verified not in {"1", "true", "yes"}:
                continue
            _add_pair(
                glossary,
                row.get("source_lang", ""),
                row.get("target_lang", ""),
                row.get("source", ""),
                row.get("target", ""),
            )


def load_glossary() -> Glossary:
    """Load builtin, verified public bitext, then highest-priority reviewed pairs."""
    glossary = builtin_glossary()
    _load_pairs_file(glossary, public_pairs_path())
    _load_pairs_file(glossary, reviewed_pairs_path())
    return glossary


def plan_route(source: str, target: str, direct: set[tuple[str, str]]) -> list[tuple[str, str]]:
    if source == target:
        return []
    if (source, target) in direct:
        return [(source, target)]
    if (
        source != "vi"
        and target != "vi"
        and (source, "vi") in direct
        and ("vi", target) in direct
    ):
        return [(source, "vi"), ("vi", target)]
    raise RouteNotReady(source, target)


class NeuralEngine:
    """Optional mT5 checkpoint for ethnic <-> vi. The glossary stays in front of it."""

    name = "mt5"

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._bundle = None

    def pairs(self) -> set[tuple[str, str]]:
        pairs: set[tuple[str, str]] = set()
        for code in ethnic_codes():
            pairs.add((code, "vi"))
            pairs.add(("vi", code))
        return pairs

    def step_name(self, source: str, target: str) -> str:
        return self.name

    def translate(self, text: str, source: str, target: str) -> str:
        model, tokenizer = self._load()
        prefixed = f"{source} {target}: {text}"
        inputs = tokenizer(prefixed, return_tensors="pt", truncation=True, max_length=128)
        output = model.generate(**inputs, max_new_tokens=128)
        return tokenizer.batch_decode(output, skip_special_tokens=True)[0]

    def _load(self):
        if self._bundle is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self._bundle = (model, tokenizer)
        return self._bundle


UNREVIEWED_WARNING = "Bản dịch máy cho tiếng dân tộc, chưa được người bản ngữ rà soát."


class Translator:
    _REVERSE_CACHE_LIMIT = 2048
    _FORWARD_CACHE_LIMIT = 4096

    def __init__(self, glossary: Glossary, neural: NeuralEngine | NllbEngine | MultiNllbEngine | None = None) -> None:
        self.glossary = glossary
        self.neural = neural
        self.codes = set(language_by_code())
        self._reverse_memory: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._forward_cache: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self._memory_lock = threading.Lock()

    def _lookup_forward(self, src_lang: str, tgt_lang: str, text: str) -> str | None:
        with self._memory_lock:
            for key_text in (normalize(text), _strip_edge_punct(text)):
                if not key_text:
                    continue
                key = (src_lang, tgt_lang, key_text)
                hit = self._forward_cache.get(key)
                if hit is not None:
                    self._forward_cache.move_to_end(key)
                    return hit
        return None

    def _remember_forward(self, src_lang: str, tgt_lang: str, src_text: str, out_text: str) -> None:
        clean_src = src_text.strip()
        clean_out = out_text.strip()
        if not clean_src or not clean_out:
            return
        with self._memory_lock:
            for key_text in (normalize(clean_src), _strip_edge_punct(clean_src)):
                if not key_text:
                    continue
                key = (src_lang, tgt_lang, key_text)
                self._forward_cache[key] = clean_out
                self._forward_cache.move_to_end(key)
            while len(self._forward_cache) > self._FORWARD_CACHE_LIMIT:
                self._forward_cache.popitem(last=False)

    def _remember_roundtrip(self, src_lang: str, tgt_lang: str, src_text: str, out_text: str) -> None:
        clean_src = src_text.strip()
        clean_out = out_text.strip()
        if not clean_src or not clean_out:
            return
        with self._memory_lock:
            for key_text in (normalize(clean_out), _strip_edge_punct(clean_out)):
                if not key_text:
                    continue
                key = (tgt_lang, src_lang, key_text)
                self._reverse_memory[key] = clean_src
                self._reverse_memory.move_to_end(key)
            while len(self._reverse_memory) > self._REVERSE_CACHE_LIMIT:
                self._reverse_memory.popitem(last=False)

    def _lookup_roundtrip(self, src_lang: str, tgt_lang: str, text: str) -> str | None:
        with self._memory_lock:
            for key_text in (normalize(text), _strip_edge_punct(text)):
                if not key_text:
                    continue
                key = (src_lang, tgt_lang, key_text)
                hit = self._reverse_memory.get(key)
                if hit is not None:
                    self._reverse_memory.move_to_end(key)
                    return hit
        return None

    def direct_pairs(self) -> set[tuple[str, str]]:
        pairs = set(self.glossary.direct_pairs())
        if self.neural is not None:
            pairs |= self.neural.pairs()
        return pairs

    def translate(self, text: str, source: str, target: str) -> dict:
        cleaned = _clean_input(text)
        if not cleaned:
            raise ValueError("empty")
        detected = None
        if source == "auto":
            found = detect_language(cleaned)
            detected = found["language"]
            if detected == "und":
                raise RouteNotReady("und", target)
            source = detected
        if source not in self.codes or target not in self.codes:
            missing = source if source not in self.codes else target
            raise UnknownLanguage(missing)
        if any(is_cham_script(char) for char in cleaned):
            # Every engine here reads Latin script; Akhar Thrah needs its own model.
            raise RouteNotReady(source, target)
        planned = plan_route(source, target, self.direct_pairs())
        current = cleaned
        steps = []
        warnings: list[str] = []
        ethnic = set(ethnic_codes())
        for step_source, step_target in planned:
            step_input = current
            hit = self.glossary.translate(step_input, step_source, step_target)
            if hit is not None:
                current = hit
                engine = "glossary"
            elif (fwd := self._lookup_forward(step_source, step_target, step_input)) is not None:
                current = fwd
                engine = self.neural.step_name(step_source, step_target) if self.neural is not None else "cached"
                if {step_source, step_target} & ethnic and UNREVIEWED_WARNING not in warnings:
                    warnings.append(UNREVIEWED_WARNING)
            elif (rt := self._lookup_roundtrip(step_source, step_target, step_input)) is not None:
                current = rt
                engine = self.neural.step_name(step_source, step_target) if self.neural is not None else "roundtrip-verified"
                if {step_source, step_target} & ethnic and UNREVIEWED_WARNING not in warnings:
                    warnings.append(UNREVIEWED_WARNING)
            elif self.neural is not None and (step_source, step_target) in self.neural.pairs():
                current = self.neural.translate(step_input, step_source, step_target)
                engine = self.neural.step_name(step_source, step_target)
                self._remember_forward(step_source, step_target, step_input, current)
                self._remember_roundtrip(step_source, step_target, step_input, current)
                if {step_source, step_target} & ethnic and UNREVIEWED_WARNING not in warnings:
                    warnings.append(UNREVIEWED_WARNING)
            else:
                raise RouteNotReady(step_source, step_target)
            steps.append(
                {
                    "source": step_source,
                    "target": step_target,
                    "engine": engine,
                    "text": current,
                }
            )
        route = "direct" if len(planned) == 1 else "pivot"
        if not planned:
            route = "identity"
        engines = [step["engine"] for step in steps]
        return {
            "text": current,
            "source_lang": source,
            "target_lang": target,
            "detected_lang": detected,
            "route": route,
            "engine": "+".join(engines) if engines else "identity",
            "warnings": warnings,
            "steps": steps,
        }


def _adapter_ready(path: str | None) -> str | None:
    """Use the path when PEFT adapter or full seq2seq weights are on disk."""
    if not path:
        return None
    folder = Path(path)
    if (folder / "adapter_config.json").is_file():
        return path
    has_weights = (folder / "model.safetensors").is_file() or (folder / "pytorch_model.bin").is_file()
    if (folder / "config.json").is_file() and has_weights:
        return path
    return None


def discover_language_adapters(
    models_root: Path,
    configured_adapter: str | None = None,
    configured_map: str | None = None,
) -> tuple[dict[str, str], str | None]:
    """Discover per-language NLLB adapters (`models/nllb-<lang>`) and optional legacy fallback."""
    per_lang: dict[str, str] = {}
    fallback: str | None = _adapter_ready(configured_adapter)

    # 1. Explicit ML_MT_ADAPTERS="tyz=models/nllb-tyz,rad=models/nllb-rad" or folder list.
    if configured_map:
        for item in configured_map.split(","):
            entry = item.strip()
            if not entry:
                continue
            if "=" in entry:
                code, raw_path = entry.split("=", 1)
                code = code.strip().lower()
                ready = _adapter_ready(raw_path.strip())
                if code in NEW_TAGS and ready:
                    per_lang[code] = ready
            else:
                ready = _adapter_ready(entry)
                if ready:
                    langs = [c for c in read_metadata(ready).get("languages", []) if c in NEW_TAGS]
                    if len(langs) == 1:
                        per_lang[langs[0]] = ready

    # 2. Auto-discover `models/nllb-<code>` folders in ML_MODELS_DIR.
    if models_root.is_dir():
        for code in sorted(NEW_TAGS):
            if code in per_lang:
                continue
            candidate = _adapter_ready(str(models_root / f"nllb-{code}"))
            if candidate:
                per_lang[code] = candidate

    # 3. If ML_MT_ADAPTER itself points to a single-language adapter, register it directly.
    if fallback:
        langs = [c for c in read_metadata(fallback).get("languages", []) if c in NEW_TAGS]
        if len(langs) == 1:
            per_lang.setdefault(langs[0], fallback)
            fallback = None

    return per_lang, fallback


def build_translator() -> Translator:
    import os

    kind = os.getenv("ML_MT_ENGINE", "glossary")
    neural = None
    if kind == "mt5":
        neural = NeuralEngine(os.getenv("ML_MT_MODEL") or "google/mt5-small")
    elif kind == "nllb":
        beams = max(1, int(os.getenv("ML_NLLB_BEAMS", "4")))
        base = os.getenv("ML_MT_MODEL") or default_nllb_base()
        per_lang, fallback = discover_language_adapters(
            models_dir(),
            os.getenv("ML_MT_ADAPTER") or None,
            os.getenv("ML_MT_ADAPTERS") or None,
        )
        if per_lang:
            max_cached = max(1, int(os.getenv("ML_NLLB_MAX_CACHED", "1")))
            neural = MultiNllbEngine(base, per_lang, fallback_adapter=fallback, beams=beams, max_cached=max_cached)
        else:
            neural = NllbEngine(base, fallback, beams=beams)
    elif kind != "glossary":
        raise ValueError(f"Unknown ML_MT_ENGINE: {kind}")
    return Translator(load_glossary(), neural)
