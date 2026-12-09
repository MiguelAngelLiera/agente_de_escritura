# Asistente de escritura creativa con control de diversidad

Proyecto final

Herramienta interactiva que propone **varias continuaciones** para un cuento, poema o letra a partir de un
fragmento del usuario. Un Transformer autorregresivo (Qwen2.5-0.5B, ajustado con **LoRA** sobre cuentos en
español) muestrea *N* continuaciones, éstas se proyectan a un **espacio latente semántico** (embeddings de
oraciones) y se eligen *k* alternativas con **Maximal Marginal Relevance (MMR)**, que equilibra coherencia
con el texto y diversidad entre alternativas. El usuario compara, elige, edita y pide más.

```
fragmento + título -> LLM (+LoRA) -> N candidatos -> embeddings -> MMR(λ) -> k alternativas
```

## Mecanismos de control creativo

| Nivel | Control | Dónde |
|---|---|---|
| Básico | Temperatura, top-k, top-p, penalización por repetición, semilla | `GenerationParams` |
| Intermedio | Condicionamiento temático por **título** (formato de entrenamiento `Título: …`) | `data.format_story` |
| Avanzado | **LoRA** y comparación con el modelo sin ajustar en la misma app | `train_lora.py` |
| Propio | **Selección MMR** en el espacio de embeddings: λ , N, k, deduplicación | `diversity.py` |

## Instalación (Windows, Quadro RTX 4000 · 8 GB)

```cmd
"%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv
.venv\Scripts\activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -c "import torch; print(torch.ones(3, device='cuda') * 2)"
pytest -q
```

## Uso

### 1. Fine-tuning LoRA (≈ 1 h)

Una corrida corta para medir velocidad y validar el dataset:

```powershell
python -m escritor.train_lora --max-docs 300 --max-steps 30 --output outputs/prueba
```

Segundos por paso que imprime y elige `--max-steps` según el tiempo disponible
(cada paso = 4 × 4 × 512 ≈ 8 k tokens):

```powershell
python -m escritor.train_lora --max-steps 1000
```

Se genera en `outputs/lora-cuentos/`: el adaptador, `metrics.json` (perplejidad base vs. LoRA) y
`loss_curve.png`.

### 2. Interfaz

```powershell
python app.py                 # usa outputs/lora-cuentos si existe
python app.py --no-adapter    # solo el modelo preentrenado
python app.py --share         # enlace público temporal
```

La casilla *Usar adaptador LoRA* permite comparar en vivo el modelo base y el ajustado. El panel
*Espacio latente* muestra la proyección PCA de los N candidatos, los elegidos y tu texto.

### 3. Experimentos

```powershell
python -m escritor.evaluate --adapter outputs/lora-cuentos --n-prompts 20
```

Con los **mismos candidatos** compara selección aleatoria vs. MMR (λ = 0.3, 0.5, 0.7), modelo base vs. LoRA
y temperaturas 0.7 / 1.0 / 1.3. Escribe en `outputs/evaluacion/`:
`resumen.csv`, `resultados.csv`, `perplejidad.json`, `diversidad_por_estrategia.png`,
`coherencia_vs_diversidad.png` y `ejemplos.md`

## Estructura

```
app.py                     interfaz Gradio
escritor/
  config.py                valores por defecto
  data.py                  carga, limpieza y partición del corpus
  train_lora.py            fine-tuning LoRA / QLoRA
  generation.py            muestreo de continuaciones (+ activar/desactivar LoRA)
  diversity.py             embeddings, MMR, métricas, PCA
  pipeline.py              generación -> selección
  evaluate.py              experimentos y figuras
tests/                     pruebas unitarias
```

## Métricas

- **Similitud entre alternativas**: coseno medio entre pares de alternativas mostradas (menor representa más diversas).
- **Coherencia con el contexto**: coseno medio entre cada alternativa y el final del texto del usuario.
- **Distinct-2**: proporción de bigramas únicos entre las alternativas.
- **Perplejidad** en cuentos de validación (base vs. LoRA).

## Datos

[`Fernandoefg/cuentos_es`](https://huggingface.co/datasets/Fernandoefg/cuentos_es) (cuentos en español).
Alternativa más simple: `robrenaud/multilingual_tinystories`.

## Referencias

- Carbonell & Goldstein (1998). *The use of MMR, diversity-based reranking for reordering documents and producing summaries.* SIGIR.
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*
- Holtzman et al. (2020). *The Curious Case of Neural Text Degeneration* (nucleus sampling).
- Li et al. (2016). *A Diversity-Promoting Objective Function for Neural Conversation Models* (distinct-n).
- Reimers & Gurevych (2019). *Sentence-BERT.*
- Foster (2023). *Generative Deep Learning*, 2.ª ed.
