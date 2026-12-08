# Video Search & QA Agent

Ask questions about long videos in natural language and get answers that point to the exact moment.
The system indexes what is **on screen** (keyframes embedded with SigLIP 2) and what is **said**
(Whisper transcript), then a Claude agent searches, looks at frames and answers with timestamp citations.

Everything runs on a laptop CPU (Intel i3-14100, 16 GB RAM, no GPU); the only remote call is the Claude API.

```
video ──► 1 fps keyframes ──► shot detection (HSV histograms) ──► segments (≤ 8 s)
     │                    └─► SigLIP 2 image embeddings ─────────┐
     └─► audio ──► Whisper large-v3-turbo (VAD, word times) ──► BM25 + MiniLM over transcript lines
                                                                 │
query ──► visual / speech / hybrid search (reciprocal rank fusion, temporal NMS) ──► timestamped segments
                                                                 │
question ──► Claude agent: search_video · view_frames · read_transcript · submit_answer
                           └─► cited time spans checked against what the agent actually inspected
```

## Results

All numbers come from the scripts in `eval/` and are stored in `results/`.

### 1. Temporal search on long videos (75 hand-annotated queries, 3 films, 33 min)

A query is a hit if a returned segment overlaps the annotated moment (±1 s).

| Image-text model | Visual queries (62) R@1 / R@5 | All queries, hybrid search R@1 / R@5 |
|---|---|---|
| CLIP ViT-B/32 (OpenAI) | 61.3 / 87.1 | 44.0 / 81.3 |
| SigLIP ViT-B/16 | 72.6 / 95.2 | 58.7 / 89.3 |
| **SigLIP 2 ViT-B/16** (default) | **77.4 / 96.8** | 54.7 / **90.7** |

Speech search on the 13 dialogue queries reaches R@1 46.2 / R@5 69.2. That is the ceiling for this
transcript: 4 of the 13 lines are missing from the transcript (shouted over battle noise), and every
line Whisper did transcribe is found in the top 5.

### 2. Speech recognition (Tears of Steel, against the official English subtitles)

| Whisper model | VAD | WER | CPU time for 12 min |
|---|---|---|---|
| small.en | default (0.5) | 40.6% | 21 s |
| small.en | off | 34.3% | 66 s |
| medium.en | default | 37.0% | 149 s |
| large-v3-turbo | off | 53.7% (invents text over music) | 299 s |
| large-v3-turbo | default | 34.3% | 165 s |
| **large-v3-turbo** | **threshold 0.15** | **26.3%** | 70 s* |

\* CPU times depend on other load on the machine; the last row was timed in a separate run.

### 3. Video question answering (41 multiple-choice questions)

Claude Opus 5.5 (effort `medium`) answers every question three ways. *Localized* means the cited
evidence overlaps the annotated moment (±2 s); *verified* means every cited span is one the system
actually looked at.

| System | Accuracy | Localized | Verified | LLM calls | Cost / question | Median latency |
|---|---|---|---|---|---|---|
| Blind (title + question, no video) | 85.4% | – | – | 1 | $0.011 | 5.0 s |
| Single-step RAG (hybrid top-3 segments, 2 frames each) | 95.1% | 65.9% | 100% | 1 | $0.015 | 4.8 s |
| **Agent** (search, view frames, read transcript) | **100%** | **95.1%** | 100% | 3.8 | $0.032 | 7.2 s |

The blind row is the important one: these are well-known open movies, and Claude answers 85% of the
multiple-choice questions without seeing anything (Tears of Steel 10/15, the other two films 25/26).
Accuracy alone therefore says little. What separates the systems is whether the answer is backed by
the right moment: the single-step baseline was right on 13 questions **without** having retrieved the
moment it was asked about, i.e. it answered from prior knowledge; the agent did that on 2. In one of
those two (`tos-05`) it said so itself: "This is inferred, not quoted."

The full run (41 questions × 3 systems) cost $2.36; every call is stored in `results/qa_runs.jsonl`.

### 4. Sanity check on a public benchmark: MSR-VTT 1k-A text-to-video retrieval

The same visual-search code on a standard benchmark: 1,000 clips, one caption each, zero-shot,
clip embedding = mean of the frame embeddings.

| Model | Frames per clip | R@1 | R@5 | R@10 | Median rank | Images/s on CPU |
|---|---|---|---|---|---|---|
| CLIP ViT-B/32 | 1 / 4 | 22.8 / 30.0 | 42.8 / 51.4 | 53.0 / 62.4 | 8 / 5 | 24.4 |
| SigLIP ViT-B/16 | 1 / 4 | 27.9 / 34.3 | 46.4 / 55.8 | 55.4 / 66.2 | 8 / 4 | 6.9 |
| **SigLIP 2 ViT-B/16** | 1 / 4 | 30.4 / **37.1** | 50.6 / **60.6** | 61.4 / **70.6** | 5 / **3** | 7.0 |

Throughput was measured while the QA evaluation ran in parallel (mostly waiting on the network).

CLIP ViT-B/32 at 30.0 R@1 is in line with the 31.2 reported for zero-shot CLIP on this split by
Portillo-Quintero et al. (2021, "A Straightforward Framework for Video Retrieval Using CLIP"),
which suggests the frame sampling and pooling are correct.
The ranking of models matches the long-video results above, and averaging 4 frames instead of
1 helps every model. SigLIP 2 is about 3.5× slower than ViT-B/32 on CPU, which is why indexing
samples one frame per second.

### 5. Faster indexing: ONNX Runtime and INT8 quantization (CPU)

Indexing time is dominated by the SigLIP 2 image encoder, so the image tower is exported to ONNX
(`vqa/onnx_encoder.py`) and quantized. Measured on the same i3-14100 (`python -m eval.onnx_bench`):

| Engine | Images/s (batch 32) | Latency (batch 1) | Cosine to PyTorch (mean / min) | Visual search R@1 / R@5 | Index 3 films (1,997 frames) |
|---|---|---|---|---|---|
| PyTorch fp32 | 7.4 | 153 ms | 1.000 / 1.000 | 77.4 / 96.8 | 268 s |
| ONNX Runtime fp32 | 7.8 | 129 ms | 1.000 / 1.000 | – | – |
| ONNX Runtime INT8, every MatMul | 16.2 | 59 ms | 0.722 / 0.588 | 33.9 / 72.6 | 126 s |
| **ONNX Runtime INT8, fc2 kept in fp32** | **11.4** | **87 ms** | **0.984 / 0.887** | **75.8 / 98.4** | **175 s** |

Default dynamic quantization is 2.2× faster and silently ruins the embeddings: visual R@1 falls from
77% to 34% while nothing errors. `eval/quant_sweep.py` tried nine settings to find out why (the ninth, int8 weight-only with int8
compute, behaves like the int8 weight-only row):

| INT8 setting | Images/s | Cosine (mean) |
|---|---|---|
| every MatMul, per-tensor / per-channel | 16.4 / 16.5 | 0.728 / 0.744 |
| weights only (attention scores in fp32), with or without fp32 pooling head | 16.2 / 15.9 | 0.744 / 0.745 |
| only the MLP layers | 12.9 | 0.751 |
| **weights only, every `fc2` in fp32** | **11.5** | **0.983** |
| weight-only int8 / int4 (MatMulNBits, fp32 activations) | 7.1 / 8.5 | 1.000 / 0.950 |

Quantizing fewer layers barely helped until the second MLP layer (`fc2`) was left out. Its input
activations contain large outliers that a single uint8 scale per tensor cannot represent, consistent
with the activation outliers reported for transformer models. Weight-only quantization keeps quality but gives no speed-up on
this CPU, so the shipped setting is INT8 with `fc2` in fp32: 1.5× faster indexing, half the model size
(372 MB → 179 MB), and search quality within noise. Enable it with `IMAGE_ENCODER=onnx-int8`.

### 6. GPU: TensorRT (script ready, not yet run)

`gpu/benchmark_gpu.py` compares PyTorch fp32 and fp16, ONNX Runtime CUDA, and TensorRT fp16 for the
same encoder. It is self-contained so it can run in a free Kaggle or Colab notebook (T4); this machine
has no NVIDIA GPU, so no GPU numbers are reported here yet.

## Deployment

```bash
docker build -t video-qa .
docker run -p 8000:8000 --env-file .env -v ./data:/app/data -v hf-cache:/home/appuser/.cache video-qa
```

The image holds code only (2.6 GB, mostly CPU PyTorch); videos, indexes and downloaded model weights
live in volumes. It runs as a non-root user and has a health check on `/api/videos`.
GitHub Actions (`.github/workflows/ci.yml`) lints with ruff, runs the unit tests, builds the image and
smoke-tests the API inside the container.

## What the evaluation caught

- **Stretched transcript times.** Whisper's segment times spanned silences (a 3-second line came back as
  62 s → 132 s), so speech hits pointed at the wrong moment. Timing each line by its first and last
  word, together with a stronger Whisper model, raised speech R@5 from 46% to 62%.
- **Speech lost under music.** The default VAD threshold dropped dialogue in loud scenes. Lowering it to
  0.15 cut WER from 35% to 26% and speech R@5 rose to 69%; four lines are still missing because Whisper
  cannot make them out at all.
- **Noisy fusion.** The first hybrid search gave every transcript line a rank, so a question about
  something visual pulled in random dialogue and hybrid scored below visual-only (R@5 64.5 vs 95.2
  on visual queries). Only lines that share a keyword or have MiniLM cosine ≥ 0.35 now take part.
- **A silent model mismatch.** OpenAI's ViT-B/32 weights need the QuickGELU variant; loading them into
  the default architecture runs without error but changes the embeddings. Fixed by using
  `ViT-B-32-quickgelu`.
- **Answer-position bias.** The first annotation draft put most correct answers first; options are now
  shuffled with a fixed seed (`eval/build_sets.py`) and spread over A–D (11/9/11/10).
- **Annotation gaps.** Two of the agent's "misses" cited a different scene that also answers the
  question (the man in red appears in six scenes; the golden room lasts 37 s, not 12 s). After checking
  the keyframes, those two spans were extended (`tos-03` from 193–253 s to six scenes, `ed-04` from 496–508 s to
  496–533 s). Localization is re-scored from the annotation files; before the fix the agent scored 90.2%.
- **Quantization that looks fine but is not.** INT8 ran 2.2× faster with no error; only the retrieval
  eval showed R@1 dropping from 77% to 34% (section 5).
- **Conflicting dependencies.** The first Docker build failed: transformers 5.x needs
  `huggingface-hub>=2`, fastembed needs `<2`. The local venv had only worked because packages were
  installed in several steps. Pinned transformers 4.57.6, which gives identical SigLIP 2 embeddings.
- **Multiple choice is too easy here.** See the blind control above. A next version should use
  open-ended answers or questions about lesser-known footage.

## Run it

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env                       # add ANTHROPIC_API_KEY

# index a video (keyframes, shots, SigLIP 2 embeddings, transcript)
.venv\Scripts\python -m vqa.cli ingest data\videos\tears_of_steel.mov

# search and ask
.venv\Scripts\python -m vqa.cli search tears_of_steel "a robot hand touching a face" --mode visual
.venv\Scripts\python -m vqa.cli ask tears_of_steel "What does Celia accuse Thom of?"

# web demo: search, ask, click a result to jump the player to that moment
.venv\Scripts\uvicorn app.main:app --port 8000
```

Evaluation: `scripts\download_data.ps1` and `scripts\ingest_all.ps1`, then `python -m eval.retrieval`, `python -m eval.asr_compare`,
`python -m eval.msrvtt`, `python -m eval.qa`, `python -m eval.onnx_bench`, `python -m eval.quant_sweep`. Unit tests: `python -m pytest` (no video, model or API key needed).

The test films are Blender Foundation open movies under Creative Commons Attribution
(Tears of Steel, Elephants Dream, Big Buck Bunny, from download.blender.org); MSR-VTT comes from
the `friedrichor/MSR-VTT` dataset on Hugging Face.

## Repository layout

```
vqa/        ingest (frames, shots, embeddings, ASR), search, Claude agent and baseline, ONNX encoder, CLI
app/        FastAPI backend and a single-page demo
eval/       annotation sets, contact-sheet tool, retrieval / ASR / QA / MSR-VTT / ONNX evaluations
gpu/        standalone GPU benchmark (PyTorch, ONNX Runtime CUDA, TensorRT)
results/    every number in this README
tests/      unit tests with fake models and a fake LLM
Dockerfile, .github/workflows/ci.yml
```

## Limitations

- The evaluation set is small (75 queries, 41 questions, 3 films) and annotated by one person from
  contact sheets of 1 fps keyframes, so spans are accurate to about ±1 s.
- Dialogue questions exist only for Tears of Steel, the one film with official subtitles to serve as
  ground truth independent of Whisper.
- Settings were chosen on the same films they are reported on (CLIP model, VAD threshold, fusion filter).
- Whisper still invents one line ("We'll see you next week.") over Big Buck Bunny's music.
- Keyframes are sampled at 1 fps, so very short events can be missed.
