# MEHEDI's Text Humanization System

A local university project that combines React/Vite, an Express API, a Python NLP engine, and custom DSA implementations. Local processing requires no database, account, paid API, or subscription. Gemini can be configured as a separate remote provider.

## Requirements

- Node.js 20.19+ (the frontend uses Vite 8)
- Python 3.10+
- Internet access once to install packages and download the free spaCy English model and local transformer models

## First-time setup

Open three PowerShell terminals from the project root.

### 1. Python NLP engine

```powershell
Set-Location .\nlp-engine
python -m pip install -r requirements.txt
python -m spacy download en_core_web_md
python download_models.py
python service.py
```

The first model download caches the paraphraser and detector locally (roughly 1.3 GB combined). After that, both models run offline. The Python service binds to `0.0.0.0:5002` by default locally; on Render it uses Render's assigned `PORT`.

### 2. Express API

```powershell
Set-Location '.\ai-project -server'
npm install
npm run dev
```

The API listens only on `127.0.0.1:3001`. It validates requests and forwards them to Python.

### 3. React frontend

```powershell
Set-Location .\ai-client
npm install
npm run dev
```

Open the Vite URL shown in the terminal (normally `http://localhost:5173`). Vite proxies `/api` requests to Express. Start the Python and Express services before processing text.

## Gemini API

The frontend has separate **Local NLP** and **Gemini API** modes. Local NLP is selected by default and sends requests only to the Python engine; it does not automatically fall back to Gemini. If local processing is unavailable, select Gemini manually. The API also supports `providerMode: "auto"` for direct callers that explicitly request local-first fallback.

Gemini is the only remote API configured by this project. Set `GEMINI_API_KEY` in the Express service's environment; `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. Use that model ID exactly (without extra suffixes). For local use, run `Copy-Item .env.example .env` from the API folder, then put the key in `.env`; the `dev` and `start` scripts load that file. For Render, add the variables from [`ai-project -server/.env.example`](./ai-project%20-server/.env.example) in the service's Environment settings. Never put a real key in `.env.example`, source code, or chat. Gemini has a limited free tier for some models; availability, quotas, and data terms depend on the selected model and account.

OpenAI and the old generic `AI_API_*` endpoint are not used. OpenAI API usage is billed separately from ChatGPT. Text sent to Gemini is processed under Google's terms; local-only mode keeps processing on your own services.

Remote rewriting does not include the local spaCy/DSA analysis. If the remote API is used for AI-text detection, its result is explicitly shown as an unvalidated language-model estimate with no calibrated probability score; it is not equivalent to the local RoBERTa detector.

## Render API and Netlify frontend deployment

The root [`netlify.toml`](./netlify.toml) configures Netlify to use `ai-client` as its base directory, run `npm run build`, publish `dist`, and set `VITE_API_URL=https://nexyn-ai-detector-server.onrender.com`. Vite reads this value at build time; the local `ai-client/.env.example` stays empty so local requests continue through the existing Vite `/api` proxy to `127.0.0.1:3001`.

Create two Render web services from this repository, in the same region:

| Service | Root directory | Build command | Start command |
| --- | --- | --- | --- |
| Express API | `ai-project -server` | `npm ci` | `npm start` |
| Python NLP (full local models) | `nlp-engine` | `python -m pip install -r requirements.txt && python -m spacy download en_core_web_md && python download_models.py` | `python service.py` |
| Python NLP (Render Free option) | `nlp-engine` | `python -m pip install -r requirements-lightweight.txt && python -m spacy download en_core_web_sm` | `python service.py` |

Render environment variables:

- **Express:** `HOST=0.0.0.0`, `CORS_ORIGIN=https://mehediths.netlify.app`, `NLP_ENGINE_URL=https://your-nlp.onrender.com/process`, `GEMINI_API_KEY` (secret; optional if you do not want Gemini fallback), and optionally `GEMINI_MODEL=gemini-3.5-flash-lite`. Render supplies `PORT`.
- **Python NLP:** set `NLP_HOST=0.0.0.0`. Render supplies `PORT`; leave `NLP_PORT` unset. The full configuration is the default. For the Render Free option, also set `NLP_MODE=lightweight` and `SPACY_MODEL=en_core_web_sm`. Set `NLP_ENGINE_URL` to the Python service's `/process` URL shown in Render. The `/detect` URL is derived by Express.
- **Netlify:** `VITE_API_URL=https://nexyn-ai-detector-server.onrender.com`. The URL is public configuration, not a secret.

`CORS_ORIGIN` accepts one or more comma-separated exact origins (no paths or wildcards), so a custom Netlify domain can be added explicitly. The Express API handles JSON preflight requests without enabling credentials. For local development, leave `CORS_ORIGIN` blank; same-origin Vite proxy requests continue to work. `HOST` defaults to loopback for Express, while `NLP_HOST` defaults to `0.0.0.0` for the Python service.

The Python HTTP listener starts before spaCy or transformer models are loaded. `GET /` and `GET /health` return JSON health responses; `HEAD /` and `HEAD /health` return HTTP 200 without a body. Render's assigned `PORT` takes precedence over `NLP_PORT`; local runs retain port 5002 by default. Requests are handled one at a time, and only the most recently used transformer model remains in the in-memory cache. The full requirements pin the official CPU-only PyTorch wheel; model files remain in the Hugging Face disk cache. Render's filesystem is ephemeral unless a persistent disk is configured; set `HF_HOME` to a mounted disk path if persistent model caching is available.

The public Express API also provides `GET /health` and `HEAD /health` as lightweight liveness checks. The frontend uses `GET /api/health`, `POST /api/humanize`, and `POST /api/detect`; Express forwards text requests to the Python service's `POST /process` and `POST /detect` routes.

Deployment limitations: the full local models cannot fit in Render Free's 512 MiB RAM. The T5 paraphraser's cached weights are about 850 MiB by themselves; the RoBERTa detector's weights are about 476 MiB before Python, spaCy, PyTorch, and inference memory. The full configuration remains the default for local use and needs a larger Render instance. The optional Free-plan configuration does not load PyTorch or Transformers: it uses spaCy `en_core_web_sm` and keeps rule-based humanization, NLP preprocessing, and DSA analysis, but disables local T5 paraphrasing and local RoBERTa detection. The small spaCy model has no static word vectors, so semantic similarity is reported as unavailable. This lightweight profile has not been verified against Render's Linux 512 MiB limit; monitor its actual memory use before relying on it.

Render Free web services cannot receive private-network requests; if both services use the Free plan, `NLP_ENGINE_URL` must use the Python service's public URL. The Python endpoints do not have authentication, and CORS is not authentication; anyone can call a public Python URL directly. This setup adds no login or paid service, so do not expose sensitive text or rely on CORS to prevent direct API use. Render free services may also sleep and have cold starts.

## Tests

```powershell
Set-Location .\nlp-engine
python -m unittest -v
```

```powershell
Set-Location '.\ai-project -server'
npm test
```

```powershell
Set-Location .\ai-client
npm run lint
npm run build
```

## NLP and DSA implementation

- spaCy `en_core_web_md` in full/local mode: sentence segmentation, POS/dependency parsing, lemmas, and averaged-vector cosine similarity. The optional lightweight deployment uses `en_core_web_sm` and has no static word vectors.
- NLTK Treebank tokenizer: independent word tokenization used for counts, readability, and edit-distance tokens. No NLTK data download is required.
- Custom Python `HashMap`: repeated word and phrase frequencies.
- Custom `Trie`: repeated 2–4 token phrase indexing.
- Custom `SentenceGraph`: related sentences connected by content-lemma overlap.
- Custom binary max-heap: ranks candidate transformations.
- Dynamic programming: weighted interval scheduling chooses a maximum-priority set of non-overlapping edits.
- Dynamic programming: word-level Levenshtein edit distance with O(min(n, m)) memory.

The transformation engine first applies a small set of explicit phrase rules (for example, “in order to” → “to”), then asks a locally cached T5 paraphrase model for sentence alternatives. Candidates that do not change words, fail key-detail checks, split into multiple sentences, or fall below the spaCy vector-similarity threshold are rejected. If no candidate passes, that sentence stays unchanged. Model rewrites can still be inaccurate or ungrammatical; review every result. This is not a grammar checker, and it does not guarantee a rewrite for every input.

The paraphraser is `humarin/chatgpt_paraphraser_on_T5_base` (OpenRAIL license); the sentence classifier is `fakespot-ai/roberta-base-ai-text-detection-v1` (Apache-2.0 license). Its training data includes human text and output from multiple LLM families. The overall signal is a word-count-weighted average of eligible sentence scores, so a single confident sentence does not determine the full passage result. Scores remain fallible model signals, not proof of authorship. The app does not contact Turnitin, QuillBot, ZeroGPT, or Copyleaks and does not fabricate scores or promise detector outcomes.

The semantic score is cosine similarity between averaged static spaCy word vectors. It is a lexical-semantic signal, not a proof of entailment or preserved meaning. Review every edit for context, grammar, facts, and citations.
