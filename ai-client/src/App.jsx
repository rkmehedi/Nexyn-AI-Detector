import { Fragment } from 'react'
import { useEffect, useState } from 'react'
import {
  Activity,
  AlertCircle,
  Check,
  Copy,
  RotateCcw,
  Sparkles,
  WandSparkles,
} from 'lucide-react'
import './App.css'

const MAX_TEXT_LENGTH = 15000
const WORD_PATTERN = /[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu
const API_BASE_URL = (import.meta.env.VITE_API_URL ?? '').trim().replace(/\/+$/, '')

function apiUrl(path) {
  return `${API_BASE_URL}${path}`
}

async function readJson(response) {
  const body = await response.text()
  try {
    return body ? JSON.parse(body) : {}
  } catch {
    throw new Error('The local API returned an invalid response.')
  }
}

function countWords(text) {
  return (text.match(WORD_PATTERN) ?? []).length
}

function isHumanizeResponse(value) {
  const analysis = value?.analysis
  return Boolean(
    typeof value?.originalText === 'string'
    && typeof value?.transformedText === 'string'
    && Array.isArray(value?.changes)
    && (value.provider === 'remote'
      ? analysis === null
      : analysis
        && Number.isInteger(analysis.wordCount)
        && Number.isInteger(analysis.sentenceCount)
        && Number.isInteger(analysis.editDistance)
        && Array.isArray(analysis.repeatedWords)
        && Array.isArray(analysis.repeatedPhrases)
        && Array.isArray(analysis.partOfSpeech)
        && Array.isArray(analysis.sentenceRelationships)
        && Array.isArray(analysis.potentialImprovements))
  )
}

function isDetectionResponse(value) {
  return Boolean(
    typeof value?.originalText === 'string'
    && Array.isArray(value?.segments)
    && value.segments.every((segment) => (
      Number.isInteger(segment.start)
      && Number.isInteger(segment.end)
      && typeof segment.text === 'string'
      && ['ai-like', 'human-like', 'uncertain'].includes(segment.label)
      && (segment.aiProbability === null
        || (typeof segment.aiProbability === 'number'
          && segment.aiProbability >= 0
          && segment.aiProbability <= 1))
    ))
    && value?.analysis
    && typeof value.analysis.overallLabel === 'string'
    && typeof value.analysis.modelTrainingScope === 'string'
    && Number.isInteger(value.analysis.analyzedSentenceCount)
    && Number.isInteger(value.analysis.skippedShortSentenceCount)
    && Number.isInteger(value.analysis.sentenceCount)
  )
}

function renderDetectionHighlights(originalText, segments) {
  const parts = []
  let cursor = 0
  for (const [index, segment] of segments.entries()) {
    parts.push(originalText.slice(cursor, segment.start))
    parts.push(
      <span className={`detector-mark ${segment.label}`} key={`${segment.start}-${index}`} title={
        segment.aiProbability === null
          ? segment.label === 'uncertain'
            ? 'Too short or uncertain; no calibrated score provided'
            : 'Remote model estimate; no calibrated score provided'
          : `Model AI-like score: ${(segment.aiProbability * 100).toFixed(0)}% · not a certainty`
      }>
        {originalText.slice(segment.start, segment.end)}
      </span>,
    )
    cursor = segment.end
  }
  parts.push(originalText.slice(cursor))
  return parts.map((part, index) => <Fragment key={index}>{part}</Fragment>)
}

function Metric({ label, value, note }) {
  return (
    <article className="metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
      {note && <small>{note}</small>}
    </article>
  )
}

function DetectionScore({ analysis }) {
  const score = analysis.meanAiProbability === null
    ? null
    : Math.round(analysis.meanAiProbability * 100)
  const signalLabel = analysis.overallLabel === 'more-ai-like-signals'
    ? 'More AI-like signals'
    : analysis.overallLabel === 'more-human-like-signals'
      ? 'More human-like signals'
      : analysis.overallLabel === 'mixed-signals'
        ? 'Mixed signals'
        : 'Not enough text'
  const scoreTone = score === null
    ? 'unavailable'
    : analysis.overallLabel === 'more-ai-like-signals'
      ? 'ai-like'
      : analysis.overallLabel === 'more-human-like-signals'
        ? 'human-like'
        : 'uncertain'

  return (
    <section className="detection-score-card" aria-label="AI text detection score">
      <div className="detection-score-copy">
        <p className="project-kicker">OVERALL MODEL SIGNAL</p>
        <h3>{signalLabel}</h3>
        <p>{score === null
          ? analysis.modelTrainingScope.startsWith('Unvalidated')
            ? 'Remote estimate; no calibrated score is provided.'
            : 'Add longer sentences to receive a score.'
          : `${analysis.analyzedSentenceCount} sentences analyzed`}</p>
      </div>
      <div className={`score-gauge ${scoreTone}`} role="img" aria-label={
        score === null ? 'AI-like model score unavailable' : `AI-like model score ${score}%`
      }>
        <svg viewBox="0 0 220 130" aria-hidden="true">
          <path className="score-gauge-track" d="M 20 110 A 90 90 0 0 1 200 110" pathLength="100" />
          <path
            className="score-gauge-fill"
            d="M 20 110 A 90 90 0 0 1 200 110"
            pathLength="100"
            strokeDasharray="100"
            strokeDashoffset={score === null ? 100 : 100 - score}
          />
        </svg>
        <div className="score-gauge-value">
          <strong>{score === null ? '—' : `${score}%`}</strong>
          <span>AI-like signal</span>
        </div>
      </div>
    </section>
  )
}

function ResultList({ title, items, emptyMessage, renderItem }) {
  return (
    <section className="result-panel">
      <h3>{title}</h3>
      {items.length ? (
        <ul>{items.map(renderItem)}</ul>
      ) : (
        <p className="muted-copy">{emptyMessage}</p>
      )}
    </section>
  )
}

function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [detectorResult, setDetectorResult] = useState(null)
  const [activePage, setActivePage] = useState('detect')
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState('')
  const [copiedText, setCopiedText] = useState('')
  const [copyError, setCopyError] = useState('')
  const [backendStatus, setBackendStatus] = useState('checking')
  const [backendMessage, setBackendMessage] = useState('')
  const [remoteConfigured, setRemoteConfigured] = useState(false)
  const [providerMode, setProviderMode] = useState('auto')
  const [healthCheckCount, setHealthCheckCount] = useState(0)

  useEffect(() => {
    let active = true
    fetch(apiUrl('/api/health'))
      .then(async (response) => {
        const data = await readJson(response)
        if (!response.ok) throw new Error(data.error ?? 'AI services are not ready.')
        const localAvailable = data.providers?.local?.available === true
        const hasRemote = data.providers?.remote?.configured === true
        if (active) {
          setRemoteConfigured(hasRemote)
          setBackendStatus(localAvailable || hasRemote ? 'online' : 'offline')
          setBackendMessage(localAvailable
            ? `${data.engine?.engine ?? 'Local NLP'} · ${data.engine?.model ?? 'ready'}`
            : hasRemote
              ? `Gemini API ready · ${data.providers.remote.model}`
              : 'Local NLP unavailable · Gemini API not configured')
        }
      })
      .catch((healthError) => {
        if (active) {
          setBackendStatus('offline')
          setBackendMessage(healthError.message)
        }
      })
    return () => {
      active = false
    }
  }, [healthCheckCount])

  async function humanizeText() {
    if (!text.trim()) return
    setIsLoading(true)
    setError('')
    setResult(null)
    try {
      const response = await fetch(apiUrl('/api/humanize'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, providerMode }),
      })
      const data = await readJson(response)
      if (!response.ok) throw new Error(data.error ?? 'The text could not be processed.')
      if (!isHumanizeResponse(data)) throw new Error('The NLP engine returned an incomplete result.')
      setResult(data)
      setDetectorResult(null)
      setBackendStatus('online')
      setBackendMessage(data.provider === 'remote'
        ? 'Gemini rewrite · local analysis unavailable'
        : 'Local T5 paraphraser · spaCy · NLTK')
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'The local NLP request failed.')
      setBackendStatus('offline')
      setBackendMessage('Local NLP service unavailable')
    } finally {
      setIsLoading(false)
    }
  }

  async function detectText() {
    if (!text.trim()) return
    setIsLoading(true)
    setError('')
    setDetectorResult(null)
    try {
      const response = await fetch(apiUrl('/api/detect'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, providerMode }),
      })
      const data = await readJson(response)
      if (!response.ok) throw new Error(data.error ?? 'The text could not be analyzed.')
      if (!isDetectionResponse(data)) throw new Error('The local detector returned an incomplete response.')
      setDetectorResult(data)
      setBackendStatus('online')
      setBackendMessage(data.provider === 'remote'
        ? 'Gemini estimate · not a calibrated detector'
        : 'Local RoBERTa detector')
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'The local detection request failed.')
      setBackendStatus('offline')
      setBackendMessage('Local NLP service unavailable')
    } finally {
      setIsLoading(false)
    }
  }

  function clearText() {
    setText('')
    setResult(null)
    setDetectorResult(null)
    setError('')
    setCopiedText('')
    setCopyError('')
  }

  async function copyResult(label, value) {
    setCopyError('')
    if (!navigator.clipboard?.writeText) {
      setCopiedText('')
      setCopyError('Clipboard access is unavailable in this browser.')
      return
    }

    try {
      await navigator.clipboard.writeText(value)
      setCopiedText(label)
    } catch {
      setCopiedText('')
      setCopyError('Could not copy text. Check browser clipboard permissions and try again.')
    }
  }

  const analysis = result?.analysis
  const wordCount = countWords(text)

  return (
    <div className="app-shell min-h-screen bg-slate-50 text-slate-800">
      <header className="site-header">
        <a className="project-brand" href="/" aria-label="MEHEDI's Text Humanization System home">
          <span className="brand-icon"><Sparkles size={18} /></span>
          <span>MEHEDI&apos;s <strong>Text Humanization System</strong></span>
        </a>
        <div className={`service-status ${backendStatus}`} role="status">
          <span className="status-dot" />
          <div>
            <strong>{backendStatus === 'checking' ? 'Checking AI services' : backendStatus === 'online' ? 'AI services ready' : 'AI services unavailable'}</strong>
            <small>{backendMessage || 'Checking local NLP and remote API availability'}</small>
          </div>
          {backendStatus === 'offline' && (
            <button type="button" className="retry-button" onClick={() => { setBackendStatus('checking'); setHealthCheckCount((count) => count + 1) }} aria-label="Retry connection">
              <RotateCcw size={15} />
            </button>
          )}
        </div>
      </header>

      <main className="main-content mx-auto">
        <section className="page-intro">
          <p className="project-kicker">DATA STRUCTURES &amp; ALGORITHMS PROJECT BY RAJESH SIR</p>
          <h1>Make your writing <span>clearer.</span></h1>
          <p className="intro-copy">
            Analyze repeated patterns, try sentence-level local paraphrases, and review every edit.
          </p>
        </section>

        <nav className="mode-tabs" aria-label="Text tools">
          <button
            type="button"
            className={activePage === 'detect' ? 'active' : ''}
            aria-current={activePage === 'detect' ? 'page' : undefined}
            onClick={() => { setActivePage('detect'); setError('') }}
          >
            AI text detection
          </button>
          <button
            type="button"
            className={activePage === 'humanize' ? 'active' : ''}
            aria-current={activePage === 'humanize' ? 'page' : undefined}
            onClick={() => { setActivePage('humanize'); setError('') }}
          >
            Humanize text
          </button>
        </nav>

        <section className="input-card" aria-labelledby="input-heading">
          <div className="card-heading">
            <div>
              <h2 id="input-heading">{activePage === 'humanize' ? 'Humanize your text' : 'Check text for AI-like patterns'}</h2>
              <p>{activePage === 'humanize'
                ? 'A local paraphrase model suggests sentence-level alternatives for review.'
                : 'The local detector classifies each long-enough sentence and marks its model estimate.'}</p>
            </div>
            <label className="provider-control">
              <Activity size={14} />
              <span>Processing</span>
              <select
                aria-label="Processing mode"
                value={providerMode}
                disabled={isLoading}
                onChange={(event) => setProviderMode(event.target.value)}
              >
                <option value="auto">Auto · local first</option>
                <option value="local">Local only</option>
                <option value="remote">
                  Gemini API only{remoteConfigured ? '' : ' · not configured'}
                </option>
              </select>
            </label>
          </div>
          <p className="provider-note">
            Auto tries your local engine first, then Gemini if local processing is unavailable. Local only never sends text to Gemini. Gemini API only remains selectable; requests report an error if Gemini is not configured on the server.
          </p>

          <label className="sr-only" htmlFor="source-text">{activePage === 'humanize' ? 'Text to humanize' : 'Text to check for AI patterns'}</label>
          <textarea
            id="source-text"
            className="source-textarea"
            placeholder={activePage === 'humanize' ? 'Paste or type your English text here...' : 'Paste the text you want to check here...'}
            value={text}
            maxLength={MAX_TEXT_LENGTH}
            disabled={isLoading}
            onChange={(event) => {
              setText(event.target.value)
              setResult(null)
              setDetectorResult(null)
              setError('')
              setCopiedText('')
              setCopyError('')
            }}
          />

          <div className="input-footer">
            <span>{wordCount} words <i /> {text.length.toLocaleString()} / {MAX_TEXT_LENGTH.toLocaleString()} characters</span>
            {text && <button type="button" className="clear-button" onClick={clearText} disabled={isLoading}>Clear text</button>}
          </div>

          <div className="submit-row">
            <button type="button" className="humanize-button" onClick={activePage === 'humanize' ? humanizeText : detectText} disabled={!text.trim() || isLoading}>
              {isLoading ? <span className="spinner" aria-hidden="true" /> : <WandSparkles size={17} />}
              {isLoading ? 'Processing text…' : activePage === 'humanize' ? 'Humanize Text' : 'Check for AI patterns'}
            </button>
          </div>
          {error && <p className="error-message" role="alert"><AlertCircle size={16} /> {error}</p>}
        </section>

        {isLoading && (
          <div className="processing-note" role="status">
            <span className="spinner" aria-hidden="true" /> {activePage === 'humanize'
              ? 'The selected provider is rewriting your text…'
              : 'The selected provider is assessing sentence patterns…'}
          </div>
        )}

        {activePage === 'humanize' && result && (
          <section className="results-section" aria-live="polite">
            <div className="results-heading">
              <div>
                <p className="project-kicker">PROCESSING COMPLETE</p>
                <h2>Original and transformed text</h2>
              </div>
              <span className="result-count"><Check size={15} /> {analysis ? `${analysis.transformationCount} changes applied` : 'Remote rewrite'}</span>
            </div>

            {!analysis && (
              <p className="method-note">
                The remote API rewrote this text because local processing was unavailable or Remote API was selected. Local NLP analysis and transformation details are not available for this result.
              </p>
            )}

            <div className="comparison-grid">
              <article className="text-result transformed-result">
                <div className="result-card-heading">
                  <div className="result-card-title"><h3>Transformed text</h3><span>{countWords(result.transformedText)} words</span></div>
                  <button type="button" className="copy-button" onClick={() => copyResult('transformed', result.transformedText)}>
                    {copiedText === 'transformed' ? <Check size={14} /> : <Copy size={14} />}
                    {copiedText === 'transformed' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <p className="result-text">{result.transformedText}</p>
              </article>
              <article className="text-result original-result">
                <div className="result-card-heading">
                  <div className="result-card-title"><h3>Original text</h3><span>{countWords(text)} words</span></div>
                  <button type="button" className="copy-button" onClick={() => copyResult('original', text)}>
                    {copiedText === 'original' ? <Check size={14} /> : <Copy size={14} />}
                    {copiedText === 'original' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <p className="result-text">{text}</p>
              </article>
            </div>
            {copyError && <p className="error-message copy-error" role="alert"><AlertCircle size={16} /> {copyError}</p>}

            {analysis && analysis.transformationCount === 0 && (
              <p className="no-change-note">The local paraphrase model did not produce an alternative that passed its similarity and key-detail checks. The original wording is shown unchanged; review it manually or try a longer passage.</p>
            )}

            {analysis && <section className="analysis-section">
              <div className="analysis-heading">
                <div><h2>Text analysis</h2><p>Results from spaCy, NLTK, and the custom DSA pipeline.</p></div>
              </div>
              <div className="metrics-grid">
                <Metric label="Words" value={analysis.wordCount} note={`${analysis.characterCount} characters`} />
                <Metric label="Sentences" value={analysis.sentenceCount} />
                <Metric label="Word edit distance" value={analysis.editDistance} note="Levenshtein · word tokens" />
                <Metric label="Passive sentences" value={analysis.passiveSentenceCount} note="spaCy dependency parse" />
                <Metric
                  label="Vector similarity"
                  value={analysis.semanticSimilarity === null ? 'N/A' : analysis.semanticSimilarity.toFixed(3)}
                  note="spaCy static-vector cosine"
                />
                <Metric label="Flesch readability" value={analysis.readabilityBefore ?? 'N/A'} note="Original text · 0–100" />
                <Metric label="Flesch readability" value={analysis.readabilityAfter ?? 'N/A'} note="Transformed text · 0–100" />
              </div>

              <div className="analysis-grid">
                <ResultList
                  title="Repeated words"
                  items={analysis.repeatedWords}
                  emptyMessage="No repeated content words found."
                  renderItem={(item) => <li key={item.word}><span>{item.word}</span><b>{item.count}×</b></li>}
                />
                <ResultList
                  title="Repeated phrases"
                  items={analysis.repeatedPhrases}
                  emptyMessage="No repeated 2–4 word phrases found."
                  renderItem={(item) => <li key={item.phrase}><span>“{item.phrase}”</span><b>{item.count}×</b></li>}
                />
                <ResultList
                  title="Applied transformations"
                  items={result.changes}
                  emptyMessage="No rule-based edit was safe to apply."
                  renderItem={(item, index) => (
                    <li className="change-item" key={`${item.before}-${index}`}>
                      <span><del>{item.before}</del><b className="change-arrow"> → </b><strong>{item.after}</strong><small>{item.reason}</small></span>
                    </li>
                  )}
                />
                <ResultList
                  title="Part-of-speech tags"
                  items={analysis.partOfSpeech.slice(0, 7)}
                  emptyMessage="No POS tags were returned."
                  renderItem={(item) => <li key={item.tag}><span>{item.tag}</span><b>{item.count}</b></li>}
                />
                <ResultList
                  title="Related sentence pairs"
                  items={analysis.sentenceRelationships}
                  emptyMessage="No sentence pairs shared enough content words."
                  renderItem={(item) => (
                    <li key={`${item.sentenceA}-${item.sentenceB}`}>
                      <span>Sentence {item.sentenceA} ↔ {item.sentenceB}</span><b>{item.similarity.toFixed(2)}</b>
                    </li>
                  )}
                />
                <ResultList
                  title="Ranked improvement candidates"
                  items={analysis.potentialImprovements}
                  emptyMessage="No supported improvement candidates were found."
                  renderItem={(item, index) => (
                    <li className="change-item" key={`${item.before}-${index}`}>
                      <span><del>{item.before}</del><b className="change-arrow"> → </b><strong>{item.after}</strong><small>{item.reason} · priority {item.priority}</small></span>
                    </li>
                  )}
                />
              </div>

              <p className="method-note">
                Similarity is cosine similarity between averaged spaCy word vectors, not a guarantee of preserved meaning. Review every edit for context, grammar, facts, and citations. No AI-detector scores are generated.
              </p>
            </section>}
          </section>
        )}

        {activePage === 'detect' && detectorResult && (
          <section className="results-section detection-results" aria-live="polite">
            <div className="results-heading">
              <div>
                <p className="project-kicker">{detectorResult.provider === 'remote' ? 'REMOTE MODEL ESTIMATE' : 'LOCAL MODEL ANALYSIS'}</p>
                <h2>AI text pattern results</h2>
              </div>
            </div>

            <DetectionScore analysis={detectorResult.analysis} />

            <article className="detector-output">
              <div className="result-card-heading">
                <h3>Sentence-by-sentence highlights</h3>
                <span>{detectorResult.analysis.analyzedSentenceCount} analyzed · {detectorResult.analysis.skippedShortSentenceCount} too short</span>
              </div>
              {detectorResult.analysis.overallLabel === 'insufficient-text' ? (
                <p className="muted-copy">There are no sentences long enough for this model to assess. Add more text and try again.</p>
              ) : (
                <p className="detector-highlighted-text">
                  {renderDetectionHighlights(detectorResult.originalText, detectorResult.segments)}
                </p>
              )}
              <div className="detector-legend" aria-label="Highlight legend">
                <span><i className="ai-like" /> AI-like model signal</span>
                <span><i className="human-like" /> Human-like model signal</span>
                <span><i className="uncertain" /> Uncertain / short sentence</span>
              </div>
              {detectorResult.provider === 'remote' && (
                <p className="method-note">{detectorResult.analysis.modelTrainingScope} No calibrated probability score is available for this result.</p>
              )}
            </article>

            <section className="analysis-section">
              <div className="analysis-heading">
                <div><h2>Detection analysis</h2><p>{detectorResult.analysis.model}</p></div>
              </div>
              <div className="metrics-grid detection-metrics">
                <Metric label="Sentences" value={detectorResult.analysis.sentenceCount} />
                <Metric label="Analyzed" value={detectorResult.analysis.analyzedSentenceCount} note="At least 6 words per sentence" />
                <Metric label="Short / skipped" value={detectorResult.analysis.skippedShortSentenceCount} />
              </div>
            </section>
          </section>
        )}
      </main>

      <footer className="site-footer">
        <span className="footer-copyright">© 2026 astermehedi</span>
        <span className="footer-mark" role="img" aria-label="M logo">M</span>
        <span className="footer-creator">Created by : <a href="https://astermehedi.netlify.app">MD MEHEDI HASSAH</a></span>
      </footer>
    </div>
  )
}

export default App
