# Indonesian Political Hoax Detection: Multimodal Text + OCR + Image

Classifies Indonesian political news and social-media posts as **hoax** or **real** from the
headline, the article body, the text inside the image (OCR) and the image itself. The project compares
unimodal and fusion models under a **grouped split**. Near-duplicate claims, reused images and
re-posts of the same event never appear on both sides of the train/test boundary, so the scores
reflect performance on new content rather than memorised duplicates.

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://indonesian-multimodal-hoax-detection-bzi7q5wxb4bvhticb4fnrb.streamlit.app)
[![Model weights on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Hugging%20Face-yellow)](https://huggingface.co/AntoniusJeffri/indonesian-multimodal-hoax-detection)

**[Live demo](https://indonesian-multimodal-hoax-detection-bzi7q5wxb4bvhticb4fnrb.streamlit.app)**: check
a political post and follow each step from the image and text to the hoax score. An animated diagram shows the
step that is running, and the result explains the values behind the score. The interface is in English and Indonesian.

![Demo: a political hoax scored by the final model, with the animated pipeline and the steps behind the score](assets/demo.png)

![Macro-F1 comparison](assets/macro_f1_comparison.png)

## My contribution

- **System design.** Helped design a classification pipeline that combines Indonesian article text, OCR text, and image features. Contributed to the grouped evaluation design, which keeps related claims and images in the same split.
- **Development.** Worked on the Python notebooks for data preparation and model comparison, and on the Streamlit demo for exploring model metrics and predictions.
- **Testing and evaluation.** Compared text-only, image-only, and fusion models on the grouped test set and audited deploy set. Used macro-F1 and confusion matrices to examine missed hoaxes and false alarms.

## Highlights

- **Final model: macro-F1 0.974 on the grouped test set** (95% CI 0.957–0.988, n = 421). On an
  independent, audited deploy set it scores **0.962** (CI 0.936–0.983, n = 241), with 7 missed hoaxes
  and 2 false alarms.
- **Leakage-aware evaluation.** 3,341 image–text pairs are grouped into 2,954 duplicate/relation
  clusters (same event, image hash, claim, OCR text or title) and split with `StratifiedGroupKFold`.
  The deploy set is audited for overlap with the training data before any metric is computed.
- **Fair architecture comparison.** Three fusion designs × two text inputs, all trained with the
  same recipe, plus four unimodal baselines. The final model was picked by **validation** macro-F1.
  The test set was not used for selection.
- **Honest statistics.** Bootstrap 95% CIs (5,000 resamples) and exact McNemar tests against the final
  model. Differences that are not significant are reported as such (see [Findings](#findings)).
- **Reproducible.** The pinned environment, seed 42 and SHA-256 hashes for the encoder weights are stored
  in each model's `contract.json`. A Streamlit app recomputes every number from the checkpoints.

## Approach

```mermaid
flowchart LR
    A[Headline + body] --> T[Text cleaning]
    I[Image] --> C[Template crop<br/>+ blur check]
    C --> O[EasyOCR]
    O --> T
    T --> B[IndoBERT<br/>frozen, 768-d]
    C --> R[ResNet-18<br/>frozen, 512-d]
    T -. caption .-> S[CLIP image–text<br/>cosine]
    C -.-> S
    B --> P1[Projection + LayerNorm]
    R --> P2[Projection + LayerNorm]
    P1 --> H[Concat + MLP head<br/>dropout 0.5]
    P2 --> H
    S --> H
    H --> Y[hoax / real]
```

| ID | Text encoder | Image encoder | Extra |
|---|---|---|---|
| DL-B1 | BiLSTM (trained) | ResNet-18 | CLIP cosine |
| **DL-B2 (final)** | **IndoBERT** (`indobenchmark/indobert-base-p1`) | **ResNet-18** | **CLIP cosine** |
| DL-B3 | IndoBERT | EfficientNet-B0 | CLIP cosine |
| U-T1 / U-T2 | BiLSTM / IndoBERT | none | none |
| U-I1 / U-I2 | none | ResNet-18 / EfficientNet-B0 | none |

The pretrained encoders stay frozen. Only the projection layers and the classification head are trained
(AdamW, class-weighted cross-entropy, up to 25 epochs, early-stopping patience 5). Each fusion model is
trained on two text inputs: *title + OCR* and *title + body + OCR*.

## Data

| Set | Pairs | Hoax | Real |
|---|---|---|---|
| Train | 2,436 | 1,029 | 1,407 |
| Validation | 484 | 218 | 266 |
| Test (grouped) | 421 | 193 | 228 |
| Deploy, audited | 241 of 502 | 143 | 98 |

Hoax items are fact-checked claims, many archived from Facebook, Instagram, TikTok and YouTube. Real items
are political news. Labels come from the collection source. The raw dataset (CSV + images) is **not** in
this repository because it contains third-party text and images.
<!-- TODO: decide how to share the data (request-only / Drive link / HF dataset) -->

## Results

Macro-F1. Full tables are in [`results/`](results).

| Model | Input | Test (n=421) | Deploy (n=241) | Missed hoax / false alarm (deploy) |
|---|---|---|---|---|
| U-T1 BiLSTM | text | 0.926 | 0.895 | 22 / 3 |
| U-T2 IndoBERT | text | 0.959 | 0.958 | 10 / 0 |
| U-I1 ResNet-18 | image | 0.856 | 0.922 | 7 / 11 |
| U-I2 EfficientNet-B0 | image | 0.863 | 0.886 | 20 / 7 |
| DL-B1 | title + body + OCR | 0.936 | 0.911 | 16 / 5 |
| **DL-B2 (final)** | **title + body + OCR** | **0.974** | **0.962** | **7 / 2** |
| DL-B3 | title + body + OCR | 0.971 | 0.970 | 4 / 3 |
| DL-B2 | title + OCR | 0.928 | 0.920 | 15 / 4 |

### Findings

- **The full article text matters.** Dropping the body (title + OCR only) costs 2–6 F1 points for
  every fusion model on both the test and deploy sets.
- **Text carries most of the signal.** Text-only IndoBERT (U-T2) is close to the final model, and
  the gap is not significant (McNemar p = 0.07 on test, 1.0 on deploy). Image-only models trail by
  about 10 points on the test set.
- **DL-B3 scores slightly higher on deploy, but the difference is not significant** (p = 0.69). The final
  choice stayed with the rule fixed before testing (best validation F1) instead of switching after
  seeing deploy results.
- **A missing article body looks like a hoax to the final model.** Every real article in the training data
  has body text. When the body was removed from 20 real audited articles, the final model flagged 18 as
  hoaxes. The demo therefore scores posts without body text with the *title + OCR* variant of DL-B2
  (macro-F1 0.920 on the deploy set).
- **A hoax written like a news report can pass as real.** In a manual test with a
  false claim that the cabinet secretary was replaced, the final model gave a hoax score below 1%. The text reads
  like ordinary news. The image-only ResNet-18 scored the same post 98%.
- **Unseen events are the hardest case.** In an event-novel hold-out (5 folds), macro-F1 on
  event-linked items drops to about 0.82 and hoax recall to about 0.79
  ([`results/event_novel_holdout.csv`](results/event_novel_holdout.csv)).

## Repository layout

```
notebooks/   01_EDA → 02_Preprocess → 03_Model → 04_Deploy (outputs kept for reading on GitHub)
app/app.py          Streamlit interface (text in strings.py, styling in style.css)
app/pipeline.py     preprocessing and frozen encoders for a new post
app/topic.py        keyword check that stops posts that are not about politics
app/flow.py         animated pipeline diagram
app/evaluation.py   model heads, checkpoint loading and metrics
app/samples/        four political example posts, with sources in samples.json
app/models/  contracts, vocabularies, test/deploy predictions (weights *.pt: Hugging Face Hub)
app/download_weights.py  fetches the weights from Hugging Face Hub
scripts/     make_light_data.py: builds the public demo data from the full deploy data
             check_pipeline.py: compares the live pipeline with the stored experiment features
             check_topic.py: measures the politics check on the full dataset
results/     CSV/JSON of test, deploy, random-vs-grouped split and event-novel results
assets/      figures for this README
MODEL_CARD.md
```

## Run it

Python 3.12, CPU is enough.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Notebooks:** put the dataset in `Dataset/` (`dataset.csv`, `Hoax/`, `Real/`) at the repo root, then
run `notebooks/01_EDA.ipynb` to `04_Deploy.ipynb` in order. Run outputs go to a temp folder, or to
`JADS_HASIL` if that variable is set. The public encoder weights download on first use.

**Demo app:**

```bash
streamlit run app/app.py
```

On first start the app downloads, with no login needed, the 10 head checkpoints (22.8 MB) from the
[model repo](https://huggingface.co/AntoniusJeffri/indonesian-multimodal-hoax-detection) and the light
demo data (5 MB) from the
[dataset repo](https://huggingface.co/datasets/AntoniusJeffri/indonesian-multimodal-hoax-detection-demo).
The demo data holds the frozen encoder features, the BiLSTM token ids, the titles and OCR snippets, but
no full article text, images or URLs. It was built with
[`scripts/make_light_data.py`](scripts/make_light_data.py) and gives predictions identical to the full
data. To use local files instead, set `HOAX_MODELS_DIR` / `HOAX_DATA_DIR`. To fetch only the
weights, run `python app/download_weights.py`. `app/requirements.txt` is a slim CPU-only set for
hosting (e.g. Streamlit Community Cloud).

Before scoring, the demo looks for Indonesian political terms and stops if it finds none. This keyword check was
added for the demo and is not part of the trained model. It accepts 231 of the 241 audited political posts (96%),
but also 117 of the 290 development posts that the dataset dropped as off-topic (40%).

The first check of a new post also downloads the public encoders (IndoBERT, CLIP, ResNet-18,
EfficientNet-B0 and EasyOCR, about 1.8 GB in total). Later checks took 8 to 14 seconds on a laptop CPU, with a peak of
1.6 GB of memory.

[`app/pipeline.py`](app/pipeline.py) repeats the preprocessing from the notebooks. To confirm that it
matches the experiment, run `python scripts/check_pipeline.py <dataset_dir> <full_deploy_data_dir>`.
On 47 audited pairs, all predictions were the same and no hoax score moved by more than 0.005. In a separate
sample of 10 pairs, one score moved by 0.06 without changing the prediction. EasyOCR does not always read an
image in exactly the same way, which accounts for most of the differences in the text features.

## Paper

*Comparing OCR-Enhanced Hybrid Models for Indonesian Multimodal Hoax Detection under Grouped Split
Evaluation*. Manuscript prepared for the Journal of Applied Data Sciences (JADS).

## Context

Final project for IS794 Deep Learning (Group 08), Information Systems Study Program.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use, limitations and ethical considerations.
