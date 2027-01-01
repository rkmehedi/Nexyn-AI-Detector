# MEHEDI's Text Humanization System

A local university project that combines React/Vite, an Express API, a Python NLP engine, and custom DSA implementations. Local processing requires no database, account, paid API, or subscription. An optional OpenAI-compatible remote API can be configured as a fallback.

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

The first model download caches the paraphraser and detector locally (roughly 1.3 GB combined). After that, both models run offline. The Python service listens only on `127.0.0.1:5002`.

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

## Optional remote API fallback

The provider selector defaults to **Auto · local first**: requests use the local Python engine, then try Gemini if local processing fails. **Local only** and **Gemini API only** can be forced in the UI.

Gemini is the only remote API configured by this project. Set `GEMINI_API_KEY` in the Express service's environment; `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. For local use, run `Copy-Item .env.example .env` from the API folder, then put the key in `.env`; the `dev` and `start` scripts load that file. For Render, add the variables from [`ai-project -server/.env.example`](./ai-project%20-server/.env.example) in the service's Environment settings. Never put a real key in `.env.example`, source code, or chat. Gemini has a limited free tier for some models; availability, quotas, and data terms depend on the selected model and account.

OpenAI and the old generic `AI_API_*` endpoint are not used. OpenAI API usage is billed separately from ChatGPT. Text sent to Gemini is processed under Google's terms; local-only mode keeps processing on your own services.

Remote rewriting does not include the local spaCy/DSA analysis. If the remote API is used for AI-text detection, its result is explicitly shown as an unvalidated language-model estimate with no calibrated probability score; it is not equivalent to the local RoBERTa detector.

For a Render deployment with separate services, bind the Node service to Render's network interface by setting `HOST=0.0.0.0`. If the Python NLP engine is a separate web service, set `NLP_HOST=0.0.0.0` and configure `NLP_ENGINE_URL` in the Node service to the Python service's `/process` URL. Local defaults remain loopback-only.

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

- spaCy `en_core_web_md`: sentence segmentation, POS/dependency parsing, lemmas, and averaged-vector cosine similarity.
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
