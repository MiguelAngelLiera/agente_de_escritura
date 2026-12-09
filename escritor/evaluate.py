"""Experimentos para la sección de Resultados del informe.

    python -m escritor.evaluate --adapter outputs/lora-cuentos --n-prompts 20

Compara, con los MISMOS candidatos por (modelo, temperatura, fragmento):
    - selección aleatoria (línea base) vs. MMR con distintos valores de lambda
    - modelo base (modalidad C) vs. modelo con LoRA (modalidad B)
    - distintas temperaturas
y calcula la perplejidad en cuentos de validación (base vs. LoRA).

Salida en --output: resultados.csv, resumen.csv, perplejidad.json, *.png, ejemplos.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import (
    DEFAULT_BASE_MODEL,
    DEFAULT_DATASET,
    DEFAULT_EMBEDDER,
    GenerationParams,
)
from .data import (
    clean_corpus,
    format_story,
    load_corpus,
    make_prompts_from_stories,
    split_corpus,
)
from .diversity import Embedder, mean_pairwise_similarity, mmr_select, random_select
from .generation import StoryGenerator
from .pipeline import selection_metrics


def parse_args(argv=None):
    """Lee los argumentos de línea de comandos de la evaluación.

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
        "--adapter", default=None, help="si se omite, solo se evalúa el modelo base"
    )
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--data", default=DEFAULT_DATASET)
    p.add_argument("--text-column")
    p.add_argument("--title-column")
    p.add_argument(
        "--prompts-file",
        help="JSONL opcional con {title, text}; si no, se usan cuentos de validación",
    )
    p.add_argument("--n-prompts", type=int, default=20)
    p.add_argument("--n-candidates", type=int, default=10)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.7, 1.0, 1.3])
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--ppl-docs", type=int, default=50)
    p.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    p.add_argument("--output", default="outputs/evaluacion")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def plots(summary: pd.DataFrame, out: Path) -> None:
    """Genera las figuras de diversidad y del compromiso coherencia-diversidad.

    Args:
        summary (pd.DataFrame): Promedios por modelo, estrategia y temperatura.
        out (Path): Carpeta donde se guardan los PNG.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) Diversidad por estrategia y modelo
    fig, ax = plt.subplots(figsize=(7, 3.8))
    piv = (
        summary.groupby(["estrategia", "modelo"])["similitud_entre_alternativas"]
        .mean()
        .unstack()
    )
    piv.plot.bar(ax=ax, rot=0)
    ax.set_ylabel("similitud coseno media entre alternativas\n(menor = más diversas)")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "diversidad_por_estrategia.png", dpi=150)
    plt.close(fig)

    # 2) Compromiso coherencia-diversidad
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for (modelo, estrategia), g in summary.groupby(["modelo", "estrategia"]):
        ax.plot(
            1 - g["similitud_entre_alternativas"],
            g["coherencia_con_contexto"],
            "o-",
            label=f"{modelo} | {estrategia}",
        )
        for _, r in g.iterrows():
            ax.annotate(
                f"T={r['temperatura']}",
                (1 - r["similitud_entre_alternativas"], r["coherencia_con_contexto"]),
                fontsize=7,
            )
    ax.set_xlabel("diversidad (1 - similitud entre alternativas)")
    ax.set_ylabel("coherencia con el contexto")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "coherencia_vs_diversidad.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    """Ejecuta los experimentos y guarda tablas, figuras y ejemplos.

    Args:
        argv (list[str] | None, optional): Argumentos de línea de comandos; None usa
            ``sys.argv``. Defaults to None.
    """
    args = parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # fragmentos de prueba
    val_rows = []
    if args.prompts_file:
        prompts = [
            json.loads(line)
            for line in Path(args.prompts_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        rows = clean_corpus(load_corpus(args.data, args.text_column, args.title_column))
        _, val_rows = split_corpus(
            rows, seed=args.seed
        )  # misma partición que train_lora
        prompts = make_prompts_from_stories(val_rows, n=args.n_prompts, seed=args.seed)
    print(f"[eval] {len(prompts)} fragmentos de prueba")

    generator = StoryGenerator(args.model, args.adapter, load_4bit=args.load_4bit)
    embedder = Embedder(args.embedder)
    models = [("base", False)] + ([("lora", True)] if generator.has_adapter else [])

    # perplejidad
    if val_rows:
        texts = [format_story(r["title"], r["text"]) for r in val_rows[: args.ppl_docs]]
        ppl = {
            name: generator.perplexity(texts, use_adapter=flag) for name, flag in models
        }
        (out / "perplejidad.json").write_text(
            json.dumps(ppl, indent=2), encoding="utf-8"
        )
        print(f"[eval] perplejidad en validación: {ppl}")

    # diversidad
    records, examples = [], []
    for pi, pr in enumerate(prompts):
        ctx_emb = embedder.encode([pr["text"][-1000:]])[0]
        for model_name, flag in models:
            for temp in args.temperatures:
                gen = GenerationParams(
                    max_new_tokens=args.max_new_tokens,
                    temperature=temp,
                    seed=args.seed + pi,
                )
                cands = generator.generate(
                    pr["title"],
                    pr["text"],
                    n=args.n_candidates,
                    params=gen,
                    use_adapter=flag,
                )
                cands = [c if c.strip() else "..." for c in cands]
                emb = embedder.encode(cands)
                pool_sim = mean_pairwise_similarity(emb)
                strategies = {
                    "aleatorio": random_select(len(cands), args.k, args.seed + pi)
                }
                for lam in args.lambdas:
                    strategies[f"mmr lambda={lam}"] = mmr_select(
                        emb, ctx_emb, args.k, lam
                    )
                for strat, idx in strategies.items():
                    chosen = [cands[i] for i in idx]
                    m = selection_metrics(chosen, emb[idx], ctx_emb)
                    records.append(
                        {
                            "fragmento": pi,
                            "modelo": model_name,
                            "temperatura": temp,
                            "estrategia": strat,
                            "similitud_pool": pool_sim,
                            **m,
                        }
                    )
                    if pi < 3 and temp == 1.0:
                        examples.append((pi, pr, model_name, strat, chosen))
        print(f"[eval] fragmento {pi + 1}/{len(prompts)}")

    df = pd.DataFrame(records)
    df.to_csv(out / "resultados.csv", index=False)
    summary = (
        df.groupby(["modelo", "estrategia", "temperatura"])[
            [
                "similitud_entre_alternativas",
                "coherencia_con_contexto",
                "distinct_2",
                "similitud_pool",
            ]
        ]
        .mean()
        .reset_index()
    )
    summary.to_csv(out / "resumen.csv", index=False)
    print(summary.round(3).to_string(index=False))
    plots(summary, out)

    # ejemplos cualitativos
    lines = ["# Ejemplos cualitativos (T = 1.0)\n"]
    last = None
    for pi, pr, model_name, strat, chosen in examples:
        if pi != last:
            lines.append(
                f"\n## Fragmento {pi + 1}: *{pr['title']}*\n\n> {pr['text']}\n"
            )
            last = pi
        lines.append(f"\n**{model_name} | {strat}**\n")
        lines += [f"{j + 1}. {c}" for j, c in enumerate(chosen)]
    (out / "ejemplos.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[eval] resultados en {out.resolve()}")


if __name__ == "__main__":
    main()
