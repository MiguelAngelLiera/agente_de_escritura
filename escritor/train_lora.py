"""Fine-tuning LoRA de un LLM base sobre el corpus de cuentos (modalidad B).

Ejemplo (Quadro RTX 4000, 8 GB):
    python -m escritor.train_lora --max-steps 1000

Salida en --output:
    adapter_model.safetensors, adapter_config.json, tokenizer...
    metrics.json          perplejidad base vs. ajustada, tokens, tiempo
    loss_curve.png        curva de pérdida (para el informe)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .config import DEFAULT_ADAPTER_DIR, DEFAULT_BASE_MODEL, DEFAULT_DATASET
from .data import clean_corpus, format_story, load_corpus, split_corpus
from .generation import pick_device_and_dtype


def parse_args(argv=None):
    """Lee los argumentos de línea de comandos del entrenamiento.

    Args:
        argv (list[str] | None, optional): Argumentos a interpretar; None usa
            ``sys.argv``. Defaults to None.

    Returns:
        argparse.Namespace: Argumentos interpretados.
    """
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument(
        "--data",
        default=DEFAULT_DATASET,
        help="hf:<repo>, archivo tabular o carpeta de .txt",
    )
    p.add_argument("--text-column")
    p.add_argument("--title-column")
    p.add_argument("--output", default=DEFAULT_ADAPTER_DIR)
    p.add_argument(
        "--max-docs", type=int, help="submuestrear el corpus (pruebas rápidas)"
    )
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument(
        "--max-steps", type=int, default=-1, help="si > 0, sustituye a --epochs"
    )
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-eval-blocks", type=int, default=200)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument(
        "--load-4bit", action="store_true", help="QLoRA (para modelos de 1.5B+ en 8 GB)"
    )
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def tokenize_and_pack(texts: list[str], tokenizer, block_size: int) -> Dataset:
    """Tokeniza los cuentos y los empaqueta en bloques de longitud fija.

    Los cuentos se concatenan separados por el token EOS; el resto final que no
    completa un bloque se descarta.

    Args:
        texts (list[str]): Cuentos ya formateados.
        tokenizer (PreTrainedTokenizerBase): Tokenizer del modelo.
        block_size (int): Longitud de cada bloque en tokens.

    Returns:
        Dataset: Dataset con una columna ``input_ids`` de bloques de ``block_size`` tokens.
    """
    eos = tokenizer.eos_token_id
    ids: list[int] = []
    for t in texts:
        ids.extend(tokenizer(t, add_special_tokens=False)["input_ids"])
        ids.append(eos)
    n_blocks = len(ids) // block_size
    blocks = [ids[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]
    return Dataset.from_dict({"input_ids": blocks})


def plot_loss(history: list[dict], path: Path) -> None:
    """Dibuja la curva de pérdida de entrenamiento y validación.

    Args:
        history (list[dict]): Registro ``trainer.state.log_history``.
        path (Path): Ruta del PNG de salida.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = [(h["step"], h["loss"]) for h in history if "loss" in h]
    evals = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    if train:
        ax.plot(*zip(*train), label="entrenamiento")
    if evals:
        ax.plot(*zip(*evals), "o-", label="validación")
    ax.set_xlabel("paso")
    ax.set_ylabel("pérdida (entropía cruzada)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    """Entrena el adaptador LoRA y guarda el adaptador, las métricas y la curva de pérdida.

    Args:
        argv (list[str] | None, optional): Argumentos de línea de comandos; None usa
            ``sys.argv``. Defaults to None.
    """
    args = parse_args(argv)
    set_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    device, dtype = pick_device_and_dtype()
    print(f"[train] dispositivo={device} dtype={dtype}")

    # datos
    rows = clean_corpus(load_corpus(args.data, args.text_column, args.title_column))
    if args.max_docs:
        rows = rows[: args.max_docs]
    train_rows, val_rows = split_corpus(rows, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    fmt = lambda rs: [format_story(r["title"], r["text"]) for r in rs]
    train_ds = tokenize_and_pack(fmt(train_rows), tokenizer, args.block_size)
    val_ds = tokenize_and_pack(fmt(val_rows), tokenizer, args.block_size)
    if len(val_ds) > args.max_eval_blocks:
        val_ds = val_ds.shuffle(seed=args.seed).select(range(args.max_eval_blocks))
    n_tokens = len(train_ds) * args.block_size
    print(
        f"[train] {len(train_rows)} cuentos train / {len(val_rows)} val | "
        f"{len(train_ds)} bloques ({n_tokens / 1e6:.1f} M tokens) | {len(val_ds)} bloques val"
    )

    # modelo + LoRA
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model_kwargs: dict = {"dtype": dtype}
    if args.load_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.load_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=not args.no_gradient_checkpointing
        )
    elif not args.no_gradient_checkpointing:
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(
        model, lora_cfg
    )  # los adaptadores se crean en fp32 (estable con fp16)
    model.print_trainable_parameters()

    use_cuda = device == "cuda"
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = (
        args.max_steps
        if args.max_steps > 0
        else math.ceil(steps_per_epoch * args.epochs)
    )
    # transformers >= 5.x renombró gradient_checkpointing -> activation_checkpointing.
    import dataclasses

    fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    ckpt = (
        "activation_checkpointing"
        if "activation_checkpointing" in fields
        else "gradient_checkpointing"
    )
    ckpt_kwargs = {
        ckpt: not args.no_gradient_checkpointing,
        f"{ckpt}_kwargs": {"use_reentrant": False},
    }
    targs = TrainingArguments(
        **ckpt_kwargs,
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(total_steps * args.warmup_frac)),
        logging_steps=max(1, min(20, total_steps // 20)),
        eval_strategy="steps",
        eval_steps=min(args.eval_steps, total_steps),
        save_strategy="steps",
        save_steps=min(args.eval_steps, total_steps),
        save_total_limit=2,
        fp16=use_cuda and dtype == torch.float16,
        bf16=use_cuda and dtype == torch.bfloat16,
        report_to="none",
        dataloader_num_workers=0,  # Windows + multiprocessing suele dar problemas
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # LoRA inicializa B = 0, así que antes de entrenar el modelo equivale al base.
    base_eval = trainer.evaluate()
    print(
        f"[train] pérdida val base = {base_eval['eval_loss']:.4f} "
        f"(ppl {math.exp(base_eval['eval_loss']):.2f}) | pasos totales ~ {total_steps}"
    )

    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    final_eval = trainer.evaluate()

    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    metrics = {
        "modelo_base": args.model,
        "datos": args.data,
        "cuentos_train": len(train_rows),
        "cuentos_val": len(val_rows),
        "tokens_train": n_tokens,
        "pasos": trainer.state.global_step,
        "minutos_entrenamiento": round(minutes, 1),
        "val_loss_base": base_eval["eval_loss"],
        "val_loss_lora": final_eval["eval_loss"],
        "ppl_base": math.exp(base_eval["eval_loss"]),
        "ppl_lora": math.exp(final_eval["eval_loss"]),
        "hiperparametros": {k: v for k, v in vars(args).items()},
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out / "log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2), encoding="utf-8"
    )
    plot_loss(trainer.state.log_history, out / "loss_curve.png")
    print(
        f"[train] listo en {minutes:.1f} min | ppl {metrics['ppl_base']:.2f} -> {metrics['ppl_lora']:.2f}"
    )
    print(f"[train] adaptador guardado en {out.resolve()}")


if __name__ == "__main__":
    main()
