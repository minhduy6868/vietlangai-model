"""Static-shape PyTorch/XLA TPU trainer for NLLB-200 LoRA (6 ethnic languages <-> vi).

    python training/finetune_nllb_tpu.py --allow-unknown-license --output /kaggle/working/nllb-ethnic

Uses fixed-length padding (padding="max_length", drop_last=True) so XLA compiles
once and executes every step on TPU v5e without dynamic-shape graph recompilations.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "training") not in sys.path:
    sys.path.insert(0, str(ROOT / "training"))

from finetune_nllb import (
    add_language_tags,
    balance_by_temperature,
    both_directions,
    cap_dev_rows,
    cap_per_language,
    check_embedding_scale,
    encode,
    has_data_rows,
    held_out_sentences,
    leaks,
    parse_langs,
    read_pairs,
    synthesize_colloquial_pairs,
    synthesize_long_pairs,
    upsample_long_sentences,
    validate_pairs,
)

from app.checkpoints import METADATA
from app.nllb import NEW_TAGS
from app.paths import default_nllb_base, reviewed_pairs_path


def _shift_tokens_right(input_ids, pad_token_id: int, decoder_start_token_id: int):

    shifted = input_ids.new_zeros(input_ids.shape)
    shifted[:, 1:] = input_ids[:, :-1].clone()
    shifted[:, 0] = decoder_start_token_id
    shifted.masked_fill_(shifted == -100, pad_token_id)
    return shifted


def static_collate(
    features: list[dict],
    pad_id: int,
    start_id: int,
    max_length: int,
) -> dict:
    """Pad every batch element to exact max_length so XLA sees static shapes only."""
    import torch

    bsz = len(features)
    input_ids = torch.full((bsz, max_length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_length), dtype=torch.long)
    labels = torch.full((bsz, max_length), -100, dtype=torch.long)

    for i, item in enumerate(features):
        src = item["input_ids"][:max_length]
        mask = item["attention_mask"][:max_length]
        lbl = item["labels"][:max_length]
        input_ids[i, : len(src)] = torch.tensor(src, dtype=torch.long)
        attention_mask[i, : len(mask)] = torch.tensor(mask, dtype=torch.long)
        labels[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "decoder_input_ids": _shift_tokens_right(labels, pad_id, start_id),
    }


def _xla_runtime():
    import torch_xla

    device = torch_xla.device() if hasattr(torch_xla, "device") else None
    sync = getattr(torch_xla, "sync", None)
    if device is None or sync is None:
        import torch_xla.core.xla_model as xm

        device = device or xm.xla_device()
        sync = sync or xm.mark_step
    return device, sync


def evaluate_loss(model, dev_loader, device, sync, pad_id: int, label_smoothing: float) -> float | None:
    import torch
    import torch.nn.functional as F

    if dev_loader is None or len(dev_loader) == 0:
        return None
    model.eval()
    total_loss = 0.0
    steps = 0
    with torch.no_grad():
        for batch in dev_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            decoder_input_ids = batch["decoder_input_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("xla", dtype=torch.bfloat16):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    use_cache=False,
                ).logits
                loss = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                    label_smoothing=label_smoothing,
                )
            sync()
            total_loss += float(loss.detach().cpu().item())
            steps += 1
    model.train()
    return round(total_loss / max(steps, 1), 6) if steps else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Static-shape PyTorch/XLA TPU trainer for NLLB-200 LoRA.")
    parser.add_argument("--train", nargs="*", type=Path, default=[ROOT / "data" / "public" / "pairs.csv"])
    parser.add_argument("--no-reviewed", action="store_true")
    parser.add_argument("--base", default=default_nllb_base())
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "nllb-ethnic")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=32, help="Per-step microbatch size on TPU chip")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--concat-ratio", type=float, default=0.25)
    parser.add_argument("--concat-min-words", type=int, default=4)
    parser.add_argument("--concat-max-sents", type=int, default=4)
    parser.add_argument("--long-min-words", type=int, default=8)
    parser.add_argument("--long-upsample", type=int, default=1)
    parser.add_argument("--colloquial-aug", type=float, default=0.20)
    parser.add_argument("--temp", type=float, default=2.0)
    parser.add_argument("--max-per-lang", type=int, default=24000)
    parser.add_argument("--max-dev-samples", type=int, default=1500)
    parser.add_argument(
        "--langs",
        nargs="+",
        default=None,
        help="Chỉ train các mã dân tộc này (vd: tyz). Mặc định: mọi ngôn ngữ trong CSV",
    )
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--allow-unknown-license", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    langs = parse_langs(args.langs)
    paths = list(args.train)
    reviewed = reviewed_pairs_path()
    if not args.no_reviewed and reviewed.is_file() and has_data_rows(reviewed):
        paths.append(reviewed)
    for path in paths:
        print(path.name, validate_pairs(path), flush=True)

    unknown_ok = args.allow_unknown_license
    dev_pairs = read_pairs(paths, "dev", unknown_ok, langs)
    held_out = held_out_sentences(dev_pairs + read_pairs(paths, "test", unknown_ok, langs))
    train_pairs = list(
        dict.fromkeys(row for row in read_pairs(paths, "train", unknown_ok, langs) if not leaks(row, held_out))
    )
    base_train = upsample_long_sentences(train_pairs, args.long_min_words, args.long_upsample)
    synth_train = synthesize_long_pairs(
        train_pairs,
        ratio=args.concat_ratio,
        min_words=args.concat_min_words,
        max_sents=args.concat_max_sents,
        seed=args.seed,
    )
    combined = balance_by_temperature(base_train + synth_train, args.temp, args.seed)
    bidir_rows = both_directions(combined, dedup=False)
    colloq_rows = synthesize_colloquial_pairs(bidir_rows, ratio=args.colloquial_aug, seed=args.seed)
    train_rows = cap_per_language(bidir_rows + colloq_rows, args.max_per_lang, args.seed)
    dev_rows = cap_dev_rows(both_directions(dev_pairs), args.max_dev_samples, args.seed)
    languages = sorted({lang for row in train_rows for lang in row[:2]} & NEW_TAGS.keys())
    counts: dict[str, int] = {}
    for src_lang, tgt_lang, *_ in train_rows:
        key = f"{src_lang}->{tgt_lang}"
        counts[key] = counts.get(key, 0) + 1
    print(
        {
            "raw_train": len(train_pairs),
            "long_upsampled": len(base_train),
            "synthesized_long": len(synth_train),
            "colloquial_aug": len(colloq_rows),
            "final_train": len(train_rows),
            "dev": len(dev_rows),
            "languages": languages,
            "directions": counts,
        },
        flush=True,
    )
    if args.dry_run:
        return
    if not languages:
        raise SystemExit("Không có câu dân tộc ↔ Việt đã duyệt để huấn luyện.")

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    torch.manual_seed(args.seed)
    device, sync = _xla_runtime()
    print(f"TPU XLA device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base)
    tag_ids = add_language_tags(tokenizer, model, languages)

    config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        task_type="SEQ_2_SEQ_LM",
        trainable_token_indices={"embed_tokens": tag_ids},
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    check_embedding_scale(model, tokenizer)
    model = model.to(device)
    model.train()

    train_features = encode(tokenizer, train_rows, args.max_length)
    dev_features = encode(tokenizer, dev_rows, args.max_length)
    random.Random(args.seed).shuffle(train_features)

    pad_id = tokenizer.pad_token_id
    start_id = model.config.decoder_start_token_id

    def collate_fn(batch: list[dict]) -> dict:
        return static_collate(batch, pad_id=pad_id, start_id=start_id, max_length=args.max_length)

    train_loader = DataLoader(
        train_features,
        batch_size=args.batch,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    dev_loader = (
        DataLoader(
            dev_features,
            batch_size=args.batch,
            shuffle=False,
            drop_last=True,
            num_workers=0,
            collate_fn=collate_fn,
        )
        if len(dev_features) >= args.batch
        else None
    )

    grad_accum = max(1, args.grad_accum)
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_optim_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(total_optim_steps * 0.03))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_optim_steps)

    started = time.time()
    global_micro = 0
    optim_step = 0
    running_loss = 0.0
    best_dev_loss: float | None = None
    best_trainable_cpu: dict[str, torch.Tensor] | None = None
    ckpt_dir = args.output / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    full_epochs = max(1, math.ceil(args.epochs))
    for epoch in range(1, full_epochs + 1):
        model.train()
        for batch in train_loader:
            if optim_step >= total_optim_steps:
                break
            global_micro += 1
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            decoder_input_ids = batch["decoder_input_ids"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("xla", dtype=torch.bfloat16):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    decoder_input_ids=decoder_input_ids,
                    use_cache=False,
                ).logits
                raw_loss = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                    label_smoothing=args.label_smoothing,
                )
                loss = raw_loss / grad_accum

            loss.backward()
            sync()
            running_loss += float(raw_loss.detach().cpu().item())

            if global_micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                sync()
                optim_step += 1

                if optim_step == 1 or optim_step % args.logging_steps == 0 or optim_step == total_optim_steps:
                    elapsed_min = (time.time() - started) / 60
                    avg_loss = running_loss / grad_accum if optim_step == 1 else running_loss / (grad_accum * args.logging_steps)
                    if optim_step > 1 and optim_step % args.logging_steps != 0:
                        rem = optim_step % args.logging_steps
                        avg_loss = running_loss / max(1, grad_accum * rem)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"epoch={epoch}/{full_epochs} step={optim_step}/{total_optim_steps} "
                        f"loss={avg_loss:.4f} lr={lr_now:.2e} elapsed={elapsed_min:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0

        dev_loss = evaluate_loss(model, dev_loader, device, sync, pad_id, args.label_smoothing)
        print(f"[epoch {epoch}] dev_loss={dev_loss}", flush=True)
        cpu_snapshot = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
        torch.save(cpu_snapshot, ckpt_dir / f"epoch-{epoch}.pt")
        if dev_loss is None or best_dev_loss is None or dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_trainable_cpu = cpu_snapshot

    model = model.to("cpu")
    if best_trainable_cpu is not None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in best_trainable_cpu:
                    param.copy_(best_trainable_cpu[name].to(dtype=param.dtype))

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, save_embedding_layers=False)
    tokenizer.save_pretrained(args.output)
    metadata = {
        "base_model": Path(args.base).name if Path(args.base).exists() else args.base,
        "method": f"lora-r{args.rank}",
        "accelerator": "tpu-v5e-8",
        "languages": languages,
        "directions": counts,
        "train_sources": [p.name for p in paths],
        "epochs": args.epochs,
        "max_length": args.max_length,
        "label_smoothing": args.label_smoothing,
        "concat_ratio": args.concat_ratio,
        "long_upsample": args.long_upsample,
        "dev_loss": best_dev_loss,
        "minutes": round((time.time() - started) / 60, 1),
    }
    (args.output / METADATA).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metadata, flush=True)


if __name__ == "__main__":
    main()
