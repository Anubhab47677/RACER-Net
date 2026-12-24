<div align="center">

# RACER-Net

### Reliability-Aware Multimodal Fusion for Image–Caption Misinformation Screening

**Understand the signal. Question the content.**

A research-oriented deep learning system that combines visual and textual representations, learns adaptive modality weights, calibrates prediction confidence, and explains modality-level sensitivity through an interactive web application.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-087EA4?logo=react&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-6-646CFF?logo=vite&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-0D9488)

[Overview](#1-project-overview) · [Screenshots](#2-application-screenshots) · [Architecture](#4-system-architecture) · [Installation](#8-installation-and-setup) · [Run](#9-running-the-application) · [API](#10-rest-api-reference) · [Research](#11-research-dashboard-and-results) · [Testing](#12-testing-and-validation)

</div>

> **Research use:** RACER-Net is a multimodal screening prototype, not a fact-checking authority, identity-document verifier or forensic proof system. Its scores reflect learned patterns in image–caption pairs and can be incorrect, especially on unfamiliar inputs.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Application screenshots](#2-application-screenshots)
3. [Key features](#3-key-features)
4. [System architecture](#4-system-architecture)
5. [Model architecture and methodology](#5-model-architecture-and-methodology)
6. [Datasets and experimental protocol](#6-datasets-and-experimental-protocol)
7. [Technology stack and repository structure](#7-technology-stack-and-repository-structure)
8. [Installation and setup](#8-installation-and-setup)
9. [Running the application](#9-running-the-application)
10. [REST API reference](#10-rest-api-reference)
11. [Research dashboard and results](#11-research-dashboard-and-results)
12. [Testing and validation](#12-testing-and-validation)
13. [Reproducibility and artifact management](#13-reproducibility-and-artifact-management)
14. [Troubleshooting](#14-troubleshooting)
15. [Limitations, responsible use and future work](#15-limitations-responsible-use-and-future-work)
16. [Acknowledgements and licensing](#16-acknowledgements-and-licensing)

## 1. Project overview

Online misinformation often combines an image with a caption that is incomplete, manipulated or misleading in context. A visual model alone may fail to understand the accompanying claim, while a text-only model cannot examine the image it describes. Even when both signals are available, their usefulness can vary with image degradation, ambiguous text and changes in the data distribution.

RACER-Net investigates whether **reliability-aware adaptive fusion** of frozen image and text representations can provide a useful alternative to fixed equal-weight fusion. It adds controlled feature corruption during training, a learned reliability mechanism, a cross-modal interaction branch, confidence calibration and modality-level sensitivity analysis.

The project has two complementary parts:

| Part | Responsibility |
| --- | --- |
| **Research pipeline** | Dataset preparation, cached feature extraction, baseline experiments, training, independent evaluation, ablation studies, calibration and robustness analysis in Google Colab. |
| **Local web application** | Restore trained artifacts, analyze an image–caption pair, expose calibrated results through FastAPI, and visualize predictions and saved aggregate research reports in React. |

### Research objectives

- Study multimodal classification of potentially misleading image–caption pairs.
- Compare reliability-aware fusion with fixed and learned fusion baselines using a common feature representation.
- Evaluate generalization on independent datasets rather than using test data for parameter fitting.
- Investigate confidence calibration, selective prediction and resilience to controlled corruption.
- Make the model's behavior more accessible through modality weights, reliability estimates and signed occlusion effects.

The application is designed for academic experimentation and demonstration. Running a prediction does not retrain the classifier or update its scalers.

## 2. Application screenshots

### Home — research prototype

![RACER-Net home page showing the project introduction and connected API](docs/images/dashboard.webp)

The home page introduces the research problem, summarizes the ResNet50–DistilBERT fusion pipeline and displays backend connectivity. Navigation provides access to the prediction workspace, research reports and project information.

### Prediction dashboard — calibrated multimodal inference

![RACER-Net prediction dashboard showing image and caption inputs, calibrated confidence, adaptive fusion weights and reliability estimates](docs/images/prediction-dashboard.webp)

The prediction workspace accepts an image and caption, supports trained model and seed selection, and shows the predicted class, raw and calibrated confidence, validation-fitted threshold, fusion weights, reliability estimates and modality attribution.

*These are actual application screenshots supplied by the project author. The displayed confidence and scores are for the individual example shown, not dataset-level accuracy or evidence that the example is factually misleading.*

## 3. Key features

| Feature | Implementation |
| --- | --- |
| Multimodal inputs | JPEG, PNG or WebP image plus a nonempty caption. |
| Frozen visual encoder | ResNet50, ImageNet V2 pretrained weights, 2,048-dimensional embedding. |
| Frozen language encoder | DistilBERT base uncased, 768-dimensional masked-mean embedding, maximum 128 tokens. |
| Adaptive fusion | Reliability estimates determine the contribution of the image and text representations. |
| Cross-modal interactions | Absolute difference and element-wise product of projected features. |
| Controlled baseline | Equal Fusion uses fixed image and text weights of 0.5 each. |
| Calibrated confidence | Validation-fitted temperature scaling, with original scores retained separately. |
| Selective prediction | Returns `uncertain` when calibrated confidence falls below the saved threshold. |
| Explainable AI | Signed probability changes from standardized mean-vector occlusion. |
| Research dashboard | Ten allowlisted aggregate reports with charts, filtering and source-data tables. |
| REST API | Multipart prediction endpoint, health status, research reports and Swagger UI. |
| Local deployment | Single-command development launcher or a single-origin compiled React deployment. |
| Validation | Architecture, encoder, inference, API, frontend, integration and deployment tests. |

## 4. System architecture

### End-to-end application

```mermaid
flowchart TD
    U[User: image and caption] --> UI[React prediction dashboard]
    UI --> API[FastAPI REST API]
    API --> VAL[Input validation and image decoding]
    VAL --> PS[Prediction service]
    PS --> IM[ResNet50 image encoder]
    PS --> TX[DistilBERT text encoder]
    IM --> SC[Original training-fitted scalers]
    TX --> SC
    SC --> M[Saved RACER-Net or Equal Fusion checkpoint]
    M --> CAL[Temperature scaling and confidence threshold]
    M --> XAI[Modality weights, reliability and occlusion]
    CAL --> OUT[Structured JSON response]
    XAI --> OUT
    OUT --> UI
    UI --> RE[Research API]
    RE --> CSV[(Allowlisted aggregate CSV reports)]
```

### Development and deployment topology

```mermaid
flowchart LR
    subgraph DEV[Development mode]
        B1[Browser] --> V[Vite: 5173]
        V -->|Same-origin API proxy| F1[FastAPI: 8000]
    end
    subgraph DEMO[Local demonstration mode]
        B2[Browser] --> F2[FastAPI: 8000]
        F2 --> R[Compiled React dist]
        F2 --> P[Prediction and research endpoints]
    end
    F1 --> A[(Local trained artifacts and reports)]
    P --> A
```

The backend lazily loads a model pipeline on the first prediction, retains one selected model–seed combination per process, and serializes inference using a lock. Switching models or seeds restores the requested saved artifacts. The health endpoint can respond before the model is loaded; a connected API is not, by itself, proof of successful inference.

The demonstration deployment serves only the compiled `frontend/dist/` directory and the defined API routes. Training files, model weights, private predictions and raw datasets must remain outside that web-facing directory.

## 5. Model architecture and methodology

### 5.1 Multimodal feature extraction

| Stage | Visual branch | Textual branch |
| --- | --- | --- |
| Input | RGB image | Caption |
| Preprocessing | ResNet50 ImageNet V2 transforms | Tokenization, padding and truncation |
| Pretrained network | ResNet50, final classification layer removed | `distilbert/distilbert-base-uncased` |
| Representation | 2,048 features | 768 features via attention-mask-aware mean pooling |
| Standardization | Original image `StandardScaler` | Original text `StandardScaler` |
| Projection | Linear 2048 → 128 | Linear 768 → 128 |

Both encoders remain frozen. The classifier operates on standardized embeddings rather than fine-tuning the full pretrained networks. The two scalers are fitted on training embeddings only and restored for validation, testing and deployment.

### 5.2 Reliability-aware fusion network

```mermaid
flowchart TD
    I[Image embedding: 2048] --> IS[Image scaler]
    T[Text embedding: 768] --> TS[Text scaler]
    IS --> V[Image projection: 128]
    TS --> W[Text projection: 128]
    V --> RV[Image reliability: sigmoid]
    W --> RT[Text reliability: sigmoid]
    RV --> G[Adaptive weights alpha and beta]
    RT --> G
    V --> F[Weighted feature sum]
    W --> F
    G --> F
    V --> X[Absolute difference and element-wise product]
    W --> X
    X --> P[Interaction projection: 256 to 128]
    F --> H[Residual fusion: weighted sum plus 0.25 interaction]
    P --> H
    H --> C[Classifier: 128 to 64 to 2]
    C --> S[Two-class probabilities]
```

Let `v` and `t` denote the 128-dimensional projected visual and textual representations. Each projection uses a linear layer, LayerNorm, GELU and dropout. Reliability heads map `128 → 32 → 1`, with sigmoid outputs `r_v` and `r_t`.

The adaptive fusion mechanism uses:

$$
\alpha = 0.5 + 0.5(r_v-r_t), \qquad \beta = 1-\alpha
$$

$$
h = \alpha v + \beta t + 0.25\,g\left([|v-t|;v\odot t]\right)
$$

Here, $g$ is the learned interaction projection, $\odot$ denotes element-wise multiplication and the semicolon denotes concatenation. The final classifier maps `128 → 64 → 2` logits. Equal Fusion serves as a fixed-weight reference without RACER-Net's adaptive reliability mechanism.

These weights determine how features are mixed inside the model. They are **not percentages of factual evidence**. Reliability scores estimate learned feature quality under the corruption-supervision objective; they are not scores of source credibility.

### 5.3 Training objective and configuration

The full model combines class-weighted cross-entropy on clean and mildly corrupted representations, mean squared error (MSE) for reliability supervision, and prediction consistency under mild corruption:

$$
\mathcal{L} = \mathcal{L}_{clean} + 0.5\mathcal{L}_{aug} + 0.5\mathcal{L}_{rel} + 0.2\mathcal{L}_{cons}
$$

| Hyperparameter | Research configuration |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | `3e-4` |
| Weight decay | `1e-3` |
| Hidden dimension / dropout | `128` / `0.4` |
| Batch size | `64` |
| Maximum epochs / early stopping patience | `25` / `4` |
| Model selection | Best validation macro F1 |
| LR scheduler | ReduceLROnPlateau, factor 0.5, patience 2 |
| Random seeds | `42`, `123`, `2026` |
| Mild / strong feature corruption severity | `0.05–0.25` / `0.5–0.9` |

The ablation suite includes `equal_control`, `no_reliability`, `no_consistency`, `no_interaction` and `racer_full`. The controlled `equal_control` ablation is distinct from the earlier Equal Fusion reference exposed in the deployed application.

### 5.4 Confidence calibration and uncertainty

Temperature scaling adjusts probability confidence without changing the learned classifier weights. A positive temperature is fitted by minimizing validation negative log-likelihood. The implementation operates on clipped log probabilities:

$$
p_{cal}=\mathrm{softmax}\left(\frac{\log(\mathrm{clip}(p,10^{-12},1))}{T}\right)
$$

The confidence threshold is the 20th percentile of maximum calibrated validation probabilities, targeting approximately 80% validation coverage. When confidence is below the model–seed-specific threshold, the application reports `uncertain`; otherwise it reports the model's predicted class.

A validation coverage target is not a guarantee of coverage, calibration quality or correctness on new inputs. Temperatures and thresholds are never fitted on deployment or independent test inputs.

### 5.5 Modality-level explainability

The application evaluates the original predicted class probability three times: with both modalities present, with the standardized image embedding replaced by zeros, and with the standardized text embedding replaced by zeros. A zero standardized vector represents the training feature mean.

$$
\Delta_{image}=p_{full}(\hat y)-p_{without\ image}(\hat y),\qquad
\Delta_{text}=p_{full}(\hat y)-p_{without\ text}(\hat y)
$$

Effects are calculated using **uncalibrated probabilities** and the original predicted class. Positive values indicate a decrease in its score when the modality is replaced; negative values indicate an increase. This is a sensitivity analysis, not causal attribution or evidence that an image or caption is false.

## 6. Datasets and experimental protocol


## Dataset Sources

RACER-Net utilizes three multimodal misinformation
and media manipulation benchmarks:

| Dataset | Research Purpose | Download Source |
|---|---|---|
| Fakeddit | Training, validation and independent testing | [Download](https://drive.google.com/drive/folders/1jU7qgDqU1je9Y0PMKJ_f31yXRo5uWGFm) |
| VERITE | Cross-dataset misinformation evaluation | [Hugging Face](https://huggingface.co/datasets/stefpapad/VERITE) |
| DGM4 | Independent media manipulation evaluation | [Hugging Face](https://huggingface.co/datasets/rshaojimmy/DGM4) |

### Official Repositories

- Fakeddit: https://github.com/entitize/Fakeddit
- VERITE: https://github.com/stevejpapad/image-text-verification
- DGM4: https://github.com/rshaojimmy/DGM4

### Data Availability

The original datasets are not redistributed through
this repository. Researchers should obtain the datasets
directly from their official sources and comply with
the respective access conditions and usage agreements.

VERITE and DGM4 are used exclusively for independent
evaluation, without fine-tuning or retraining on
their samples.

### Experimental design

1. Prepare manifests, verify sample IDs, acquire authorized images and preserve the original train/validation/test split.
2. Extract frozen image and text embeddings; verify feature signatures and label alignment before reusing caches.
3. Fit training-only scalers and train baselines, adaptive fusion models and RACER-Net ablations.
4. Select checkpoints using validation macro F1, then evaluate saved checkpoints on independent datasets.
5. Audit development/evaluation overlap using decoded image hashes and normalized text. Exclude invalid records and exact-pair overlaps; retain a stricter disjoint subset for additional analysis. This is not a near-duplicate or semantic leakage guarantee.
6. Fit temperatures and selective-prediction thresholds on validation predictions, then evaluate calibration, risk–coverage, input corruption, modality occlusion and paired bootstrap comparisons on independent predictions.

The research notebook defines 35 saved model–seed entries for independent evaluation; the local application exposes four selected checkpoints rather than every research baseline. The original training labels are `0 = fake`, `1 = real`; independent evaluation normalizes them to `0 = real`, `1 = fake`. The deployment translates original labels into named class scores to avoid ambiguous numeric interpretations.

### Evaluation metrics

| Category | Metrics and analysis |
| --- | --- |
| Classification | Accuracy, macro precision, macro recall, macro F1, ROC-AUC, average precision where applicable |
| Calibration | Expected calibration error (ECE), maximum calibration error (MCE), Brier score and negative log-likelihood |
| Selective prediction | Coverage, accepted accuracy, selective risk and risk–coverage curves |
| Robustness | Clean versus corrupted inputs, including JPEG compression, blur, word deletion and combined corruption |
| Explainability | Signed modality effects, prediction flip rates and aggregate sensitivity comparisons |
| Statistical comparison | Paired bootstrap performance differences and confidence intervals |

Macro F1 weights each class equally, making it a useful primary classification measure when class frequencies differ. No numerical benchmark claims are inferred from the application screenshots. Use the actual verified aggregate CSVs for quantitative comparisons. Reconcile dataset counts, provenance and any recovered predictions before publishing research results; an earlier VERITE manifest contained 1,001 records rather than the expected 1,000.

## 7. Technology stack and repository structure

| Layer | Technology |
| --- | --- |
| Training and inference | Python, PyTorch, Torchvision, Transformers |
| Numerical processing | NumPy, pandas, SciPy, scikit-learn, joblib |
| Image processing | Pillow |
| Web API | FastAPI, Uvicorn, Pydantic, python-multipart |
| Web interface | React 18, Vite 6, JavaScript, responsive CSS |
| Tests | pytest, HTTPX, Node's built-in test runner |
| Research environment | Google Colab, Jupyter notebook, Google Drive artifact storage |

### Repository layout

The following is the expected consolidated project layout after the development packages have been merged. Model files and result CSVs are required local artifacts; they may be distributed separately from the Git repository.

```text
RACER-Net/
├── README.md
├── docs/
│   └── images/
│       ├── dashboard.webp
│       └── prediction-dashboard.webp
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI application
│   │   ├── deployment.py            # Serve the compiled React application
│   │   ├── api/                     # Health, prediction and research routes
│   │   ├── core/                    # Paths, model seeds, device and upload limits
│   │   ├── ml/                      # Encoders, scalers, classifiers and inference
│   │   │   ├── racer_net.py
│   │   │   ├── baseline.py
│   │   │   ├── image_encoder.py
│   │   │   ├── text_encoder.py
│   │   │   ├── preprocessing.py
│   │   │   ├── model_loader.py
│   │   │   ├── inference.py
│   │   │   ├── calibration.py
│   │   │   └── explainability.py
│   │   ├── schemas/                 # Structured response models
│   │   ├── services/                # Prediction and aggregate report services
│   │   └── utils/                   # Image validation and decoding
│   └── tests/                       # Unit, contract and deployment tests
├── frontend/
│   ├── src/
│   │   ├── components/              # Upload and prediction result components
│   │   ├── pages/                   # Prediction and research dashboards
│   │   ├── services/                # API client and research data processing
│   │   ├── App.jsx                  # Navigation and application layout
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── tests/
│   ├── index.html
│   ├── .env.example
│   ├── package.json
│   └── vite.config.js
├── scripts/
│   ├── download_encoders.py
│   ├── test_prediction.py
│   ├── start_local.py
│   ├── check_integration.py
│   ├── final_validation.py
│   ├── start_demo.py
│   └── check_demo.py
├── models/                          # Restore separately when not tracked
│   ├── checkpoints/
│   ├── scalers/
│   ├── calibration/
│   └── encoders/
├── results/
│   ├── phase5/                      # Approved independent evaluation reports
│   └── phase6/                      # Approved advanced research reports
└── requirements-api.txt
```

Research notebook: `RACER_Net_Implementation_Corrected.ipynb` (or the project's latest reviewed Colab notebook). If publishing the notebook, include the reviewed version with sensitive outputs and private data removed. Do not include a local virtual environment, `node_modules`, or raw private datasets.

## 8. Installation and setup

### 8.1 Prerequisites

- Git and a recent supported Python version. Python 3.10 or newer is the suggested starting point; use a version compatible with the saved dependency environment and platform-specific PyTorch wheels.
- Node.js 22 LTS is recommended; the frontend specifies Node `>=20.19.0`.
- Enough disk space for pretrained encoders (approximately 350 MB of downloads, plus dependencies, weights and temporary space).
- The original trained checkpoints, scalers, label mapping and validation calibration parameters. Installing dependencies alone does not create these artifacts.
- An internet connection for initial package installation and encoder downloads. Inference uses local model files afterwards.

The commands below assume that the repository contains the consolidated implementation through Phase 7.13. Replace the example GitHub URL with this repository's actual clone URL.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/RACER-Net.git
cd RACER-Net
```

### 8.2 Python virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 8.3 Backend dependencies

Prefer the dependency lock recorded from a working local environment, if included and compatible with your system:

```bash
python -m pip install -r requirements-local-lock.txt
```

If the lock is not provided, the following is a starting installation for the implementation (not a fully pinned reproducibility lock). Install the appropriate CPU or CUDA PyTorch wheels for your OS using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
python -m pip install torch torchvision
python -m pip install "scikit-learn==1.6.1" numpy pandas scipy joblib pillow transformers huggingface_hub safetensors pytest
python -m pip install -r requirements-api.txt
python -m pip check
```

Use the version of scikit-learn that produced the original scalers. The recovered project scaler was successfully loaded with **scikit-learn 1.6.1**. Do not blindly upgrade a verified ML environment. The saved API dependency file specifies FastAPI, Uvicorn, python-multipart and HTTPX; FastAPI installs its compatible Pydantic dependency.

### 8.4 Frontend dependencies

From the repository root:

```bash
cd frontend
npm ci
cd ..
```

Use `npm ci` when a committed `package-lock.json` exists. Otherwise use `npm install` in `frontend/` and retain the generated lockfile for future installations.

### 8.5 Restore trained model artifacts

Place the **original trusted artifacts from the same verified research run** in the following locations:

```text
models/
├── checkpoints/
│   ├── racer_full_seed_42.pt
│   ├── racer_full_seed_123.pt
│   ├── racer_full_seed_2026.pt
│   └── equal_seed_42.pt
├── scalers/
│   ├── fusion_image_scaler.joblib
│   └── fusion_text_scaler.joblib
├── calibration/
│   ├── label_mapping.json
│   └── calibration_parameters.json
└── encoders/
    ├── resnet50/
    │   └── resnet50-11ad3fa6.pth
    ├── distilbert/                  # Config, tokenizer and model weights
    └── encoder_versions.json       # Generated by download helper
```

| Application model | Supported seed(s) | Checkpoint origin in Colab |
| --- | --- | --- |
| `racer_full` | 42, 123, 2026 | `checkpoints/phase4/racer_net/racer_full_seed_<seed>.pt` |
| `equal` | 42 | `checkpoints/phase4/gated_fusion/equal_seed_42.pt` |
| Image/text scalers | Shared | `checkpoints/phase4/fusion_image_scaler.joblib`, `fusion_text_scaler.joblib` |
| Label mapping | Shared | `results/phase5/label_mapping.json` |
| Calibration parameters | Model and seed specific | `results/phase6/calibration_parameters.json` |

Calibration JSON keys are `racer_full_42`, `racer_full_123`, `racer_full_2026` and `B4D_Equal_Fusion_42` for the deployed models. Copy the generated file, not invented parameter values. Never fit replacement scalers on test or live examples. If a scaler is damaged, re-export the original binary from the trusted training environment and verify its checksum.

Download the frozen encoders if they are not already present:

```bash
python -m scripts.download_encoders
```

If the training revision of DistilBERT is known, use `python -m scripts.download_encoders --revision COMMIT_HASH` on initial download. The helper records the resolved revision and encoder versions. A newly resolved revision is not proof of exact numerical parity with historical Colab embeddings. Restore the original encoder artifacts when available.

### 8.6 Configuration

| Variable | Default / behavior |
| --- | --- |
| `RACER_DEVICE` | `cpu`; optionally set `cuda` if a compatible GPU runtime is installed |
| `VITE_API_BASE_URL` | Empty; relative `/api` requests, proxied by Vite during development |
| Backend URL | `http://127.0.0.1:8000` |
| Development frontend URL | `http://127.0.0.1:5173` |

Copy `frontend/.env.example` to `frontend/.env` if needed, and use:

```dotenv
VITE_API_BASE_URL=
```

To use CUDA in PowerShell, set `$env:RACER_DEVICE = "cuda"` before starting the backend. In Bash, use `export RACER_DEVICE=cuda`. CPU mode is the default and requires no CUDA installation. A GPU must be supported by the installed PyTorch build.

## 9. Running the application

### 9.1 Recommended — single-server demonstration

Run from the repository root with the virtual environment activated and frontend dependencies installed:

```bash
python -m scripts.start_demo
```

This command builds the React frontend, starts one Uvicorn worker on the loopback interface, checks API connectivity and opens a browser. It uses port **8000** only. To suppress browser opening, add `--no-browser`. Keep the terminal running; `Ctrl+C` stops the server started by the launcher.

| Page | Local URL |
| --- | --- |
| Home | [http://127.0.0.1:8000/](http://127.0.0.1:8000/) |
| Prediction dashboard | [http://127.0.0.1:8000/#dashboard](http://127.0.0.1:8000/#dashboard) |
| Research dashboard | [http://127.0.0.1:8000/#research](http://127.0.0.1:8000/#research) |
| About | [http://127.0.0.1:8000/#about](http://127.0.0.1:8000/#about) |
| Swagger UI | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| Health endpoint | [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health) |

### 9.2 Development — automatic two-server launcher

```bash
python -m scripts.start_local
```

This starts FastAPI on port 8000 and Vite on port 5173, checks the API proxy and writes logs to `logs/`. Stop existing project servers before launching to prevent port conflicts.

Open [http://127.0.0.1:5173](http://127.0.0.1:5173) for the development frontend.

### 9.3 Development — start backend and frontend manually

**Terminal 1: backend** (repository root, active virtual environment)

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2: frontend** (repository root)

```bash
cd frontend
npm run dev
```

Keep both terminals open. The default Vite configuration forwards `/api` requests to the backend. Use either this workflow or the automatic launcher, not both simultaneously.

### 9.4 Manual compiled deployment

If a manual build is preferred, ensure `VITE_API_BASE_URL` is empty in the frontend environment and execute:

```bash
cd frontend
npm run build
cd ..
python -m uvicorn backend.app.deployment:create_deployment_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

The build output is `frontend/dist/`. The FastAPI deployment factory serves that directory and preserves the existing API routes. The single-server setup is intended for a local demonstration, not public production hosting. GitHub Pages alone cannot run the Python inference service.

### 9.5 Command-line inference

From the repository root, with a permitted local image at `data/demo/news.jpg` (replace this path with your actual test image):

```bash
python -m scripts.test_prediction --image "data/demo/news.jpg" --text "Enter the caption associated with this image" --model racer_full --seed 42
```

Compare the fixed fusion baseline:

```bash
python -m scripts.test_prediction --image "data/demo/news.jpg" --text "Enter the caption associated with this image" --model equal --seed 42
```

The CLI returns JSON. Optional flags `--raw` and `--no-explain` disable calibration and occlusion respectively for diagnostic comparisons. The API normally enables both.

## 10. REST API reference

The REST API provides typed JSON responses and interactive OpenAPI documentation at `/docs`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service status, supported model seeds, loaded model and device |
| POST | `/api/predict` | Image–caption classification with calibrated confidence and explanation |
| GET | `/api/research/reports` | Available allowlisted aggregate reports |
| GET | `/api/research/reports/{report_id}` | Report columns, row count and records |
| GET | `/openapi.json` | Machine-readable OpenAPI schema |

### Prediction request

Content type: `multipart/form-data`.

| Form field | Type | Required / default |
| --- | --- | --- |
| `image` | File | Required; JPEG, PNG or WebP, non-animated, at most 10 MiB and 20 megapixels |
| `text` | String | Required; 1–4,000 characters after trimming |
| `model` | String | `racer_full` (default) or `equal` |
| `seed` | Integer | 42 (default); RACER-Net also supports 123 and 2026 |

For example, use the following in PowerShell (replace the image path and caption):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/predict" -F "image=@data/demo/news.jpg" -F "text=A caption for the supplied image" -F "model=racer_full" -F "seed=42"
```

In Bash, use `curl` instead of `curl.exe`. The same request can be submitted in Swagger UI using **POST /api/predict → Try it out → Execute**.

### Prediction response fields

| Field | Interpretation |
| --- | --- |
| `model`, `seed` | Selected saved checkpoint |
| `prediction` | `likely_authentic`, `potentially_misleading` or `uncertain` |
| `model_prediction` | Underlying binary classifier decision before abstention |
| `raw_label` | Original training label: 0 = fake, 1 = real |
| `probabilities`, `raw_probabilities` | Calibrated and raw named scores (`authentic`, `misleading`) |
| `confidence`, `raw_confidence` | Maximum calibrated and raw scores |
| `calibrated`, `accepted` | Calibration status and threshold acceptance |
| `calibration` | Temperature, threshold and target validation coverage |
| `logits` | Named raw classifier logits |
| `fusion_weights` | Image and text feature mixing weights |
| `modality_reliability` | Feature-quality estimates; `null` for Equal Fusion |
| `modality_attribution` | Signed, uncalibrated mean-occlusion effects and target class |
| `disclaimer` | Research-use interpretation notice |

All probability, confidence and modality reliability values are returned as fractions, not percentage integers. Attribution effects are signed probability differences. A model score is not the probability that a real-world claim is actually false.

### Error handling

| HTTP status | Typical cause |
| --- | --- |
| 413 | Upload or request exceeds size limit |
| 422 | Invalid image, empty/oversized caption or unsupported model–seed pair |
| 404 | Missing or unsupported research report / API route |
| 503 | Required model artifacts or runtime unavailable |
| 500 | Inference or report processing failure; inspect local server logs |

## 11. Research dashboard and results

The dashboard reads real aggregate CSVs exported from Colab. It does not fabricate metrics when a report is missing. Copy the following files into the local project while preserving their relative paths:

| Report ID | File under `results/` |
| --- | --- |
| `independent_evaluation` | `phase5/independent_evaluation_summary.csv` |
| `cross_dataset_f1` | `phase5/cross_dataset_f1_comparison.csv` |
| `racer_vs_equal` | `phase5/racer_vs_equal_fusion.csv` |
| `calibration` | `phase6/calibration_summary.csv` |
| `validation_calibration` | `phase6/validation_calibration.csv` |
| `selective_prediction` | `phase6/selective_prediction_results.csv` |
| `risk_coverage` | `phase6/risk_coverage_results.csv` |
| `robustness` | `phase6/real_robustness_summary.csv` |
| `modality_attribution` | `phase6/modality_attribution_summary.csv` |
| `paired_bootstrap` | `phase6/paired_bootstrap_comparison.csv` |

The report service uses an explicit allowlist and checks paths, headers and row limits. Ordinary reports are limited to 20,000 rows; the risk–coverage report permits 50,000 rows. All reports are limited to 8 MiB each. Keep private prediction arrays, record-level manifests and any restricted dataset material out of the public repository and the frontend build.

### Export the reports from Colab

After running and verifying the research notebook, execute the following in Colab. Adjust the Drive mount if necessary.

```python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from google.colab import drive, files

drive.mount('/content/drive')
root = Path('/content/drive/MyDrive/RACER-Net/results')
reports = [
    'phase5/independent_evaluation_summary.csv',
    'phase5/cross_dataset_f1_comparison.csv',
    'phase5/racer_vs_equal_fusion.csv',
    'phase6/calibration_summary.csv',
    'phase6/validation_calibration.csv',
    'phase6/selective_prediction_results.csv',
    'phase6/risk_coverage_results.csv',
    'phase6/real_robustness_summary.csv',
    'phase6/modality_attribution_summary.csv',
    'phase6/paired_bootstrap_comparison.csv',
]
missing = [name for name in reports if not (root / name).is_file()]
assert not missing, f'Missing reports: {missing}'
output = Path('/content/RACER_Research_Reports.zip')
with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
    for name in reports:
        archive.write(root / name, arcname='results/' + name)
files.download(str(output))
```

Extract this archive into the local repository root. Only share aggregate reports that have been reviewed for privacy and research validity.

## 12. Testing and validation

### 12.1 Backend tests

```bash
python -m pytest backend/tests -v
```

Tests cover model shapes and fusion behavior, feature extraction, label mapping, calibration, attribution, image validation, API contracts, report restrictions and deployment. Some tests require actual locally restored artifacts; the real API integration tests are opt-in.

To enable the real API tests:

```powershell
$env:RACER_RUN_REAL_API = "1"
python -m pytest backend/tests/test_api_real.py -v
Remove-Item Env:RACER_RUN_REAL_API
```

On Linux/macOS: `RACER_RUN_REAL_API=1 python -m pytest backend/tests/test_api_real.py -v`.

### 12.2 Frontend tests and build

```bash
cd frontend
npm test
npm run build
cd ..
```

### 12.3 Complete automated validation

Stop running demonstration servers if memory is limited, then run:

```bash
python -m scripts.final_validation
```

The runner executes backend tests (including enabled real API tests), frontend tests and the production frontend build. It saves logs, JUnit XML and `summary.json` under `logs/final_validation_<timestamp>/`. Review failures and skipped cases rather than treating an incomplete run as successful.

### 12.4 Live development integration

With both development servers running, open a separate activated terminal:

```bash
python -m scripts.check_integration --require-reports
python -m scripts.check_integration --require-reports --real
python -m scripts.final_validation --live
```

The final live check exercises all four supported model–seed combinations, recalculates calibration from saved parameters, checks prediction repeatability and verifies nonempty report access.

### 12.5 Live single-server deployment validation

With `scripts.start_demo` running on port 8000, use:

```bash
python -m scripts.check_demo
python -m scripts.check_demo --real
```

Use these commands for the compiled deployment rather than the development-only `--live` validation against port 5173.

Finally, test navigation, upload preview, both model choices, seed switching, confidence display, research filters and responsive layout manually in a browser. Unit and integration tests establish software behavior, not real-world classification accuracy. Only publish passing results from actual test logs.

## 13. Reproducibility and artifact management

### Research workflow

The Colab research notebook contains the original training and evaluation workflow through Phase 6. The local application implements Phase 7 and restores the resulting artifacts. A fresh clone does not reproduce trained results unless the required artifacts, permitted datasets and matching environment are supplied.

- Keep original dataset splits and label mapping unchanged; record sample counts and exclusions.
- Verify feature cache signatures, checkpoint configurations and prediction–label alignment.
- Preserve original training-fitted scalers and model–seed-specific temperatures and thresholds.
- Record encoder revisions, package versions and the exact research run associated with each report.
- Use validation data for fitting and selection, not independent test sets.

Save the working Python environment after successful local tests:

```powershell
python -m pip freeze | Set-Content -Encoding utf8 requirements-local-lock.txt
python --version
node --version
npm --version
```

On Bash, use `python -m pip freeze > requirements-local-lock.txt`. Keep `frontend/package-lock.json`. A platform-specific freeze is a reproducibility record, not a guarantee of cross-platform installation.

### Recommended GitHub hygiene

Commit source code, reviewed notebooks, dependency manifests, this README, documentation screenshots and approved aggregate metrics. Distribute large trained artifacts separately using an appropriate authorized storage mechanism, such as Git LFS or controlled release assets, only if their licenses permit redistribution. Document artifact checksums and acquisition steps; do not commit secrets or private data.

Suggested root `.gitignore` entries (merge with existing rules rather than replacing them blindly):

```gitignore
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
frontend/node_modules/
frontend/dist/
logs/
.env
.env.*
!.env.example
*.bak
*.bak.*
scaler_repair/
models/checkpoints/
models/scalers/
models/encoders/
RACER-Net-private/
datasets/raw/
datasets/processed/
data/features/
```

Decide separately whether the small calibration and label mapping files are approved for publication. The runtime still needs all required files in their documented locations even if Git ignores them. Never deserialize untrusted joblib or PyTorch checkpoint files.

## 14. Troubleshooting

| Issue | Resolution |
| --- | --- |
| `WinError 10061` / connection refused | Start the appropriate backend and frontend processes; check the URL and port. |
| Port 5173 or 8000 already occupied | Stop the earlier RACER-Net instance in its own terminal with `Ctrl+C`. Identify the owning process before stopping anything else. |
| `npm` not recognized | Install a compatible Node.js version and reopen your terminal. |
| Frontend build missing | Install frontend dependencies and run `npm run build` inside `frontend/`. |
| HTTP 503 / model unavailable | Check required checkpoint, encoder, scaler and calibration paths; inspect backend logs. |
| `KeyError` while loading a scaler | Restore the original trusted binary from Colab and verify the SHA-256 checksum before replacement. |
| scikit-learn version warning | Match the version that produced the saved scaler; the recovered text scaler uses 1.6.1. |
| Encoder files missing | Restore original encoder files or run `python -m scripts.download_encoders`. |
| Missing research reports | Export all ten approved aggregate CSVs from the verified Colab run. |
| Unexpected predictions on unfamiliar inputs | Inspect model scope and distribution shift; confidence does not establish correctness. |

For development, inspect `logs/backend.log` and `logs/frontend.log`. For the compiled demo, inspect `logs/demo_build.log` and `logs/demo_server.log`.

Useful Windows connectivity checks:

```powershell
Test-NetConnection 127.0.0.1 -Port 8000
Test-NetConnection 127.0.0.1 -Port 5173
Get-NetTCPConnection -LocalPort 5173 -State Listen
```

Port 5173 is required only in the two-server development configuration, not the single-server demonstration.

## 15. Limitations, responsible use and future work

RACER-Net learns associations in the supplied image–caption datasets. It does not retrieve evidence, establish source provenance, detect all types of manipulation or verify a person's identity. A correctly paired image and caption may be classified incorrectly, and an apparently confident result may be wrong. Calibration on validation data does not guarantee calibrated probabilities under distribution shift. Modality reliability and occlusion values should be interpreted as model behavior, not independent proof of truth.

The current deployment is loopback-only. Public hosting requires additional authentication, authorization, HTTPS, abuse prevention, rate limits, hardened uploads, privacy and retention controls, monitoring, resource planning and security review. Do not expose the existing development server directly to the internet.

Potential extensions include near-duplicate leakage audits, broader external validation, stronger out-of-distribution detection, comparison against additional pretrained encoders, evidence retrieval with source attribution, and a separately validated public deployment. These are future directions, not claims of completed functionality.

## 16. Acknowledgements and licensing

This academic research prototype builds on the following public research and software resources:

- [Fakeddit: A New Multimodal Benchmark Dataset for Fine-grained Fake News Detection](https://github.com/entitize/Fakeddit)
- [VERITE: Image–Text Verification benchmark](https://github.com/stevejpapad/image-text-verification)
- [DGM4: Detecting and Grounding Multi-Modal Media Manipulation](https://github.com/rshaojimmy/DGM4)
- [Deep Residual Learning for Image Recognition (ResNet)](https://arxiv.org/abs/1512.03385)
- [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- [PyTorch](https://pytorch.org/), [Hugging Face Transformers](https://huggingface.co/docs/transformers/), [scikit-learn](https://scikit-learn.org/), [FastAPI](https://fastapi.tiangolo.com/) and [React](https://react.dev/).

Respect the original licenses, dataset terms of use, model-weight distribution restrictions and institutional policies. No project-specific open-source license is asserted here; the repository owner should add an appropriate reviewed license before granting reuse permissions. The screenshots document the application interface; any third-party imagery appearing in sample inputs remains subject to its applicable rights.

---

## Author

**Anubhab Samantaray**

- GitHub: [@Anubhab47677](https://github.com/Anubhab47677)
- LinkedIn: [Anubhab Samantaray](https://www.linkedin.com/in/anubhab-samantaray/)

Computer Science & Engineering — Artificial Intelligence and Machine Learning

---

<div align="center">

**RACER-Net · Multimodal AI Research Prototype**

Built for reproducible experimentation, interpretable model behavior and responsible misinformation screening.

<div align="center">

**If you find this project useful, consider giving the repository a star.**

</div>
