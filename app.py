"""Interfaz Gradio del asistente de escritura.

python app.py                                   # modelo base + adaptador
python app.py --adapter outputs/lora-cuentos    # adaptador explícito
python app.py --no-adapter                      # solo modelo preentrenado
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from escritor.config import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_BASE_MODEL,
    DEFAULT_EMBEDDER,
    DiversityParams,
    GenerationParams,
)
from escritor.diversity import Embedder
from escritor.generation import StoryGenerator
from escritor.pipeline import CreativeAssistant, Suggestion

MAX_K = 5
COLORS = ["#2a6fdb", "#e0663a", "#2e9e6a", "#9b51e0", "#c9a227"]

EJEMPLO_TITULO = "La llave de los espejos"
EJEMPLO_TEXTO = (
    "El día que desapareció la última persona capaz de mentir, todos los espejos de la ciudad "
    "comenzaron a mostrar escenas que aún no habían ocurrido. Nadie les prestó demasiada atención "
    "hasta que, una mañana, todos reflejaron exactamente lo mismo: una niña de espaldas, sosteniendo "
    "una llave, frente a una puerta que no existía en ningún lugar conocido."
)


def latent_plot(s: Suggestion):
    """Dibuja el mapa 2D (PCA) del espacio de embeddings.

    Args:
        s (Suggestion): Sugerencia con coordenadas, candidatos y alternativas elegidas.

    Returns:
        matplotlib.figure.Figure: Figura con los candidatos descartados, las alternativas
        numeradas en orden de selección y el contexto.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    pts, ctx = s.coords[:-1], s.coords[-1]
    ax.scatter(pts[:, 0], pts[:, 1], c="#b8b8b8", s=40, label="candidatos descartados")
    for rank, i in enumerate(s.selected):
        ax.scatter(
            pts[i, 0],
            pts[i, 1],
            c=COLORS[rank % len(COLORS)],
            s=140,
            edgecolors="black",
            zorder=3,
        )
        ax.annotate(
            str(rank + 1),
            pts[i],
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            weight="bold",
            zorder=4,
        )
    ax.scatter(
        *ctx, marker="*", c="black", s=220, label="tu texto (contexto)", zorder=3
    )
    ax.set_title("Espacio semántico de las continuaciones (PCA)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def metrics_md(s: Suggestion) -> str:
    """Da formato Markdown a las métricas de una sugerencia.

    Args:
        s (Suggestion): Sugerencia con sus métricas.

    Returns:
        str: Texto Markdown con candidatos, similitud, coherencia y distinct-2.
    """
    m = s.metrics
    return (
        f"**Candidatos generados:** {m['candidatos_generados']} ({m['candidatos_unicos']} únicos)  \n"
        f"**Similitud media entre alternativas:** {m['similitud_entre_alternativas']:.3f} "
        f"*(menor = más distintas)*  \n"
        f"**Coherencia con tu texto:** {m['coherencia_con_contexto']:.3f}  \n"
        f"**Distinct-2:** {m['distinct_2']:.3f}"
    )


def join_text(story: str, addition: str) -> str:
    """Agrega una alternativa al final del texto del usuario.

    Args:
        story (str): Texto actual.
        addition (str): Alternativa elegida.

    Returns:
        str: Texto con la alternativa añadida, separada por un espacio si hace falta.
    """
    addition = addition.strip()
    if not addition:
        return story
    if not story or story.endswith(("\n", " ")):
        return story + addition
    return story + " " + addition


def build_app(assistant: CreativeAssistant) -> gr.Blocks:
    """Construye la interfaz Gradio.

    Args:
        assistant (CreativeAssistant): Asistente que genera y selecciona las alternativas.

    Returns:
        gr.Blocks: Aplicación lista para ``launch()``.
    """
    has_adapter = assistant.generator.has_adapter

    def suggest(
        title,
        story,
        temperature,
        top_k,
        top_p,
        rep_pen,
        max_tokens,
        seed,
        n_cand,
        k,
        lam,
        strategy,
        use_adapter,
    ):
        """Genera alternativas con los controles de la interfaz.

        Args:
            title (str): Título o tema.
            story (str): Texto del usuario.
            temperature (float): Temperatura de muestreo.
            top_k (float): Top-k (0 lo desactiva).
            top_p (float): Top-p.
            rep_pen (float): Penalización por repetición.
            max_tokens (float): Longitud máxima de cada continuación en tokens.
            seed (float | None): Semilla; un valor negativo la deja aleatoria.
            n_cand (float): Número de candidatos muestreados.
            k (float): Número de alternativas mostradas.
            lam (float): Valor de lambda para MMR.
            strategy (str): Opción elegida en el selector de estrategia.
            use_adapter (bool): Si se usa el adaptador LoRA.

        Raises:
            gr.Error: Si el texto del usuario está vacío.

        Returns:
            list: Actualizaciones de los cuadros y botones de alternativas, el Markdown de
            métricas y la figura del espacio latente.
        """
        if not story.strip():
            raise gr.Error(
                "Se recomienda escribir o pegar primero el inicio del texto."
            )
        k = int(k)
        gen = GenerationParams(
            max_new_tokens=int(max_tokens),
            temperature=temperature,
            top_k=int(top_k),
            top_p=top_p,
            repetition_penalty=rep_pen,
            seed=int(seed) if seed is not None and seed >= 0 else None,
        )
        div = DiversityParams(
            n_candidates=max(int(n_cand), k),
            k=k,
            lambda_=lam,
            strategy="mmr" if strategy.startswith("MMR") else "aleatorio",
        )
        s = assistant.suggest(title, story, gen, div, use_adapter=use_adapter)
        updates = []
        for i in range(MAX_K):
            if i < len(s.alternatives):
                updates.append(gr.update(value=s.alternatives[i], visible=True))
            else:
                updates.append(gr.update(value="", visible=False))
        btns = [gr.update(visible=i < len(s.alternatives)) for i in range(MAX_K)]
        fig = latent_plot(s)
        return [*updates, *btns, metrics_md(s), fig]

    def accept(story, alt, history):
        """Agrega una alternativa al texto y guarda la versión anterior.

        Args:
            story (str): Texto actual.
            alt (str): Alternativa elegida (posiblemente editada).
            history (list[str]): Versiones anteriores del texto.

        Returns:
            tuple[str, list[str]]: Texto nuevo e historial actualizado.
        """
        return join_text(story, alt), history + [story]

    def undo(story, history):
        """Recupera la versión anterior del texto.

        Args:
            story (str): Texto actual.
            history (list[str]): Versiones anteriores del texto.

        Returns:
            tuple[str, list[str]]: Texto anterior e historial sin esa versión; si el
            historial está vacío, no cambia nada.
        """
        if not history:
            return story, history
        return history[-1], history[:-1]

    with gr.Blocks(title="Asistente de escritura creativa") as demo:
        gr.Markdown(
            "# Asistente de escritura creativa\n"
            "Se recomienda escribir el inicio de un cuento, poema o letra. El modelo muestrea varias continuaciones, "
            "las proyecta a un espacio semántico y elige alternativas **coherentes pero distintas entre sí** "
            "(MMR). Después se puede elegir una, editarla y pedir más."
        )
        history = gr.State([])
        with gr.Row():
            with gr.Column(scale=3):
                title = gr.Textbox(
                    label="Título / tema (condiciona la generación)",
                    value=EJEMPLO_TITULO,
                )
                story = gr.Textbox(label="Tu texto", value=EJEMPLO_TEXTO, lines=12)
                with gr.Row():
                    go = gr.Button("Sugerir continuaciones", variant="primary")
                    undo_btn = gr.Button("Deshacer")
            with gr.Column(scale=2):
                with gr.Accordion("Control creativo", open=True):
                    temperature = gr.Slider(
                        0.1, 2.0, 0.9, step=0.05, label="Temperatura"
                    )
                    top_k = gr.Slider(
                        0, 200, 50, step=1, label="Top-k (0 = desactivado)"
                    )
                    top_p = gr.Slider(
                        0.1, 1.0, 0.95, step=0.01, label="Top-p (nucleus)"
                    )
                    rep_pen = gr.Slider(
                        1.0, 2.0, 1.15, step=0.05, label="Penalización por repetición"
                    )
                    max_tokens = gr.Slider(
                        20, 200, 80, step=10, label="Longitud máxima (tokens)"
                    )
                    seed = gr.Number(-1, label="Semilla (-1 = aleatoria)", precision=0)
                with gr.Accordion("Control de diversidad", open=True):
                    strategy = gr.Radio(
                        ["MMR (coherencia + diversidad)", "Aleatorio (línea base)"],
                        value="MMR (coherencia + diversidad)",
                        label="Selección",
                    )
                    n_cand = gr.Slider(
                        2, 30, 10, step=1, label="Candidatos muestreados (N)"
                    )
                    k = gr.Slider(
                        1, MAX_K, 3, step=1, label="Alternativas mostradas (k)"
                    )
                    lam = gr.Slider(
                        0.0,
                        1.0,
                        0.5,
                        step=0.05,
                        label="lambda: 0 = máxima diversidad | 1 = máxima coherencia",
                    )
                    use_adapter = gr.Checkbox(
                        has_adapter,
                        label="Usar adaptador LoRA (cuentos)",
                        interactive=has_adapter,
                    )

        alt_boxes, alt_btns = [], []
        with gr.Row():
            for i in range(MAX_K):
                with gr.Column():
                    alt_boxes.append(
                        gr.Textbox(
                            label=f"Alternativa {i + 1}",
                            lines=5,
                            visible=False,
                            interactive=True,
                        )
                    )
                    alt_btns.append(
                        gr.Button(f"Usar alternativa {i + 1}", visible=False, size="sm")
                    )
        with gr.Row():
            metrics = gr.Markdown()
            plot = gr.Plot(label="Espacio latente")

        inputs = [
            title,
            story,
            temperature,
            top_k,
            top_p,
            rep_pen,
            max_tokens,
            seed,
            n_cand,
            k,
            lam,
            strategy,
            use_adapter,
        ]
        go.click(suggest, inputs, [*alt_boxes, *alt_btns, metrics, plot])
        for box, btn in zip(alt_boxes, alt_btns):
            btn.click(accept, [story, box, history], [story, history])
        undo_btn.click(undo, [story, history], [story, history])
    return demo


def main():
    """Lee los argumentos, carga los modelos y lanza la interfaz."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default=DEFAULT_BASE_MODEL)
    p.add_argument(
        "--adapter", default=None, help=f"por defecto {DEFAULT_ADAPTER_DIR} si existe"
    )
    p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--embedder", default=DEFAULT_EMBEDDER)
    p.add_argument(
        "--share", action="store_true", help="enlace público temporal de Gradio"
    )
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    adapter = None
    if not args.no_adapter:
        adapter = args.adapter or (
            DEFAULT_ADAPTER_DIR
            if (Path(DEFAULT_ADAPTER_DIR) / "adapter_config.json").exists()
            else None
        )
    print(f"[app] modelo={args.model} adaptador={adapter}")
    generator = StoryGenerator(args.model, adapter, load_4bit=args.load_4bit)
    embedder = Embedder(args.embedder)
    build_app(CreativeAssistant(generator, embedder)).launch(
        share=args.share, server_port=args.port
    )


if __name__ == "__main__":
    main()
