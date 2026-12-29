# MEHEDI's Text Humanization System

A local university project that combines React/Vite, an Express API, a Python NLP engine, and custom DSA implementations. It requires no database, account, paid API, or subscription.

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
