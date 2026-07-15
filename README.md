# 🔎 SuperweightSearch

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erikiss/SuperweightSearch/blob/main/notebooks/SuperWeightSearch.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Super Weights in LLMs finden, manipulieren und selektiv trainieren** — eine
Colab-taugliche Reproduktion von zwei Papern:

| Paper | Kernbefund |
|---|---|
| Yu et al. (2024), *The Super Weight in Large Language Models* ([arXiv:2411.07191](https://arxiv.org/abs/2411.07191)) | Einzelne skalare Gewichte (meist in `mlp.down_proj` früher Layer) sind so wichtig, dass ihr Entfernen die Perplexity um **2–3 Größenordnungen** verschlechtert und Zero-Shot-Accuracy auf Rate-Niveau drückt. Auffindbar **datenfrei mit einem einzigen Forward-Pass**. |
| Subramanian, Akinfaderin & Sehwag (2026, AWS · COLM 2026), *Super Weights in LLMs and the Failure of Selective Training* ([arXiv:2607.08733](https://arxiv.org/abs/2607.08733)) | **Wichtigkeit ≠ Trainierbarkeit:** Feintuning *nur* der Super-Weight-Koordinaten (100–8.192 Parameter) kollabiert OLMo-1B/7B auf Rate-Niveau; Nachbarschaften bis ~36K Parameter helfen nicht. **Gleich viele zufällige** Koordinaten derselben `down_proj`-Layer verbessern dagegen die Baseline — und **LoRA** (~0,16 % der Parameter, strukturiert über ganze Matrizen) funktioniert. |

*(English: A Colab-first reproduction of the LLM super-weight papers — detect
super weights in one forward pass, ablate/scale them, and reproduce the
"failure of selective training" experiment. Everything below in German; the
code and docstrings are English.)*

---

## 🚀 Schnellstart (Google Colab)

1. Badge oben anklicken (oder: <https://colab.research.google.com/github/erikiss/SuperweightSearch/blob/main/notebooks/SuperWeightSearch.ipynb>).
2. In Colab: **Laufzeit → Laufzeittyp ändern → A100 GPU** (T4/L4 reicht für OLMo-1B).
3. **Alles ausführen.** Defaults: `OLMo-1B` + `QUICK=True` → komplett in ca. **45–60 min**, kein Hugging-Face-Login nötig.

> Solange der Branch `claude/model-google-colab-vhlsgf` noch nicht nach `main`
> gemerged ist, den Badge-Link entsprechend mit diesem Branch-Namen öffnen —
> das Setup im Notebook probiert beim Klonen automatisch erst den Branch, dann `main`.

## Was das Notebook macht

**Teil 1 — Finden.** Hooks auf allen `mlp.down_proj`-Layern protokollieren pro
Kanal die betragsmaximalen Ein-/Ausgänge eines einzigen Forward-Passes. Wegen
`Y = W·X` verrät ein gleichzeitiger Eingangs-Spike (Kanal *j*) und
Ausgangs-Spike (Kanal *i*) den Matrixeintrag `W[i, j]` — das Super Weight.
Iterativ (Kandidat nullen, erneut messen) findet man alle. Abgleich mit den
Referenz-Koordinaten aus Yu et al. inklusive.

**Teil 2 — Spielen.** Super Weight entfernen (→ Perplexity-Explosion,
Kauderwelsch-Generierung, Stopwort-Masse steigt), gegen Kontrollen vergleichen
(7.000 zufällige bzw. größte andere Gewichte: kaum Schaden), Skalierungs-Sweep
λ ∈ [0, 3], und der Mechanismus-Beweis: Gewicht weg, aber Super-Aktivierung am
`down_proj`-Ausgang wieder injiziert → Qualität kommt größtenteils zurück.

**Teil 3 — Selektiv trainieren (Kernexperiment).** Alle Arme sehen identische
WikiText-2-Batches, zwischen den Armen wird das Modell exakt zurückgesetzt:

- **Super Weights** (Budgets 100 → 8.192, SWs immer enthalten),
- **Nachbarschaft** (Index-Blöcke um die SWs, bis ~36K),
- **Zufall** (gleiche Layer, gleiche Anzahl, zufällige Positionen),
- **LoRA** (Rang 8, Attention bzw. `down_proj`).

Erwartetes Bild (Paper): SW-Arme ≈ Rate-Niveau, Zufall ≥ Baseline, LoRA
funktioniert. Ein eigener *Sparse-AdamW* führt fp32-Masterwerte nur für die
gewählten Koordinaten (bf16-Rundung würde Mini-Updates verschlucken), und
`verify_only_targets_changed()` beweist nach jedem Arm, dass alle übrigen
Gewichte bit-identisch blieben.

**Teil 4 — Spielwiese.** Slider für den Skalierungsfaktor, beliebige
Koordinaten anstoßen, Ergebnisse als JSON exportieren.

## Nutzung ohne Notebook

```bash
pip install -e .

# Super Weights eines Modells finden
python scripts/run_detection.py --model allenai/OLMo-1B-0724-hf --json sws.json

# Das komplette Selective-Training-Experiment
python scripts/run_selective_training.py --model allenai/OLMo-1B-0724-hf \
    --budgets 100 1024 8192 --steps 200 --json results.json
```

```python
from superweights import load_model, detect_super_weights, SuperWeightEditor, perplexity

model, tok = load_model("mistralai/Mistral-7B-v0.1")
sws, report = detect_super_weights(model, tok)     # ein Forward-Pass, iterativ
with SuperWeightEditor(model, sws).removed():      # reversibel!
    print(perplexity(model, tok))                  # 💥
```

## Repo-Struktur

```
superweights/
├── detect.py       # Ein-Pass-Detektion, iterative Suche, Super-Aktivierungs-Trace
├── manipulate.py   # SuperWeightEditor (zero/scale/set, Kontextmanager),
│                   # RandomAblation-Kontrollen, SuperActivationPatcher
├── evaluate.py     # WikiText-2-Perplexity, Mini-Zero-Shot-Suite (ARC/HellaSwag/SciQ …),
│                   # Generierung, Stopwort-Masse
├── training.py     # CoordinateSets (SW/Nachbarschaft/Zufall), Sparse-AdamW,
│                   # SelectiveTrainer (mit Isolations-Beweis), Mini-LoRA
├── known.py        # Referenz-Koordinaten aus Yu et al., Tabelle 1
├── plotting.py     # alle Abbildungen (validierte, farbfehlsichtigkeits-sichere Palette)
└── model_utils.py  # Modell-Loading, down_proj-Suche (Llama/Mistral/OLMo/Phi/Qwen/…)
notebooks/SuperWeightSearch.ipynb   # DAS Colab-Notebook (deutsch)
scripts/                            # CLI-Versionen von Detektion & Experiment
```

## Hardware

| Modell | VRAM (bf16) | Colab-GPU |
|---|---|---|
| `allenai/OLMo-1B-0724-hf` (Default) | ~3 GB | T4 reicht, A100 fix |
| `allenai/OLMo-7B-0724-hf` (Paper-Setting) | ~15 GB + Training-Overhead | A100 (40 GB) |
| `mistralai/Mistral-7B-v0.1`, `huggyllama/llama-7b` | ~15 GB | A100 / L4 |
| `microsoft/Phi-3-mini-4k-instruct` | ~8 GB | L4 / A100 |

## Reproduktionsgrad & Annahmen (Transparenz)

Das COLM-2026-Paper war beim Bau dieses Repos nur über Abstract/Metadaten
zugänglich. **Aus dem Paper übernommen:** Modelle (OLMo-1B/7B), Budgets
(100–8.192, Nachbarschaft ≤ 36K), das Zufalls-Kontrolldesign (gleiche Layer,
gleiche Anzahl), die LoRA-Vergleiche (Attention ~0,16 % und `down_proj`) und
die Erfolgsmetrik (Zero-Shot-Accuracy vs. Rate-Niveau). **Annahmen dieses
Repos:** die Erweiterung der SW-Koordinatenmenge auf größere Budgets (Ranking
nach Beitrag `|W[i,j]|·max|X_j|`), Trainingskorpus (WikiText-2), Lernraten und
Schrittzahlen — alles im Notebook konfigurierbar. Die Koordinaten in
`known.py` sind teils aus dem Gedächtnis transkribiert und entsprechend
markiert; maßgeblich ist immer der Detektor.

## Referenzen

- Mengxia Yu et al., *The Super Weight in Large Language Models*, arXiv:2411.07191 · [offizieller Code](https://github.com/mengxiayu/LLMSuperWeight)
- Shreyas Subramanian, Adewale Akinfaderin, Akarsha Sehwag, *Super Weights in LLMs and the Failure of Selective Training*, arXiv:2607.08733, COLM 2026

Lizenz: [MIT](LICENSE)
