
import { Fragment } from 'react'
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  Check,
  Copy,
  Copyright,
  RotateCcw,
  Sparkles,
  WandSparkles,
} from 'lucide-react'
import './App.css'

// const MAX_TEXT_LENGTH = 15000
// const WORD_PATTERN = /[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu

const MAX_TEXT_LENGTH = 15000
const WORD_PATTERN = /[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu

// const API_BASE_URL = (import.meta.env.VITE_API_URL ?? '')
//   .trim()
//   .replace(/\/+$/, '')
const API_BASE_URL = 'https://nexyn-ai-detector-server.onrender.com'
const LOCAL_ENGINE_WAKE_TIMEOUT_MS = 120_000
const LOCAL_HEALTH_REQUEST_TIMEOUT_MS = 10_000
const LOCAL_HEALTH_RETRY_INTERVAL_MS = 2_500

function apiUrl(path) {
  return `${API_BASE_URL}${path}`
}

async function apiRequest(path, options = {}) {
  let response

  try {
    response = await fetch(apiUrl(path), {
      ...options,
      headers: {
        Accept: 'application/json',
        ...(options.body ? { 'Content-Type': 'application/json' } : {}),
        ...options.headers,
      },
    })
  } catch {
    throw new Error(
      'Cannot connect to the backend server. Check the backend URL, server status, and CORS configuration.'
    )
  }

  const body = await response.text()
  let data

  try {
    data = body ? JSON.parse(body) : {}
  } catch {
    throw new Error(
      `Backend returned an invalid response (${response.status}). Check that the API endpoint is correct.`
    )
  }

  if (!response.ok) {
    const error = new Error(
      data.error || data.message || `Backend request failed (${response.status}).`
    )
    error.status = response.status
    throw error
  }

  return data
}

function countWords(text) {
  return (text.match(WORD_PATTERN) ?? []).length
}

function isHumanizeResponse(value) {
  const analysis = value?.analysis

  return Boolean(
    typeof value?.originalText === 'string' &&
    typeof value?.transformedText === 'string' &&
    Array.isArray(value?.changes) &&
    (
      value.provider === 'remote'
        ? analysis === null
        : analysis &&
          Number.isInteger(analysis.wordCount) &&
          Number.isInteger(analysis.sentenceCount) &&
          Number.isInteger(analysis.editDistance) &&
          Array.isArray(analysis.repeatedWords) &&
          Array.isArray(analysis.repeatedPhrases) &&
          Array.isArray(analysis.partOfSpeech) &&
          Array.isArray(analysis.sentenceRelationships) &&
          Array.isArray(analysis.potentialImprovements)
    )
  )
}

function isDetectionResponse(value) {
  return Boolean(
    typeof value?.originalText === 'string' &&
    Array.isArray(value?.segments) &&
    value.segments.every((segment) =>
      Number.isInteger(segment.start) &&
      Number.isInteger(segment.end) &&
      typeof segment.text === 'string' &&
      ['ai-like', 'human-like', 'uncertain'].includes(segment.label) &&
      (
        segment.aiProbability === null ||
        (
          typeof segment.aiProbability === 'number' &&
          segment.aiProbability >= 0 &&
          segment.aiProbability <= 1
        )
      )
    ) &&
    value?.analysis &&
    typeof value.analysis.overallLabel === 'string' &&
    typeof value.analysis.modelTrainingScope === 'string' &&
    Number.isInteger(value.analysis.analyzedSentenceCount) &&
    Number.isInteger(value.analysis.skippedShortSentenceCount) &&
    Number.isInteger(value.analysis.sentenceCount)
  )
}

function isLocalEngineUnavailable(error) {
  return error instanceof Error && (
    error.status === 502
    || (
      error.status === 503
      && !/disabled in NLP_MODE=lightweight/iu.test(error.message)
    )
    || error.message.startsWith('Cannot connect to the backend server.')
  )
}

function renderDetectionHighlights(originalText, segments) {
  const parts = []
  let cursor = 0

  for (const [index, segment] of segments.entries()) {
    parts.push(originalText.slice(cursor, segment.start))

    parts.push(
      <span
        className={`detector-mark ${segment.label}`}
        key={`${segment.start}-${index}`}
        title={
          segment.aiProbability === null
            ? segment.label === 'uncertain'
              ? 'Too short or uncertain; no calibrated score provided'
              : 'Remote model estimate; no calibrated score provided'
            : `Model AI-like score: ${(segment.aiProbability * 100).toFixed(0)}% · not a certainty`
        }
      >
        {originalText.slice(segment.start, segment.end)}
      </span>
    )

    cursor = segment.end
  }

  parts.push(originalText.slice(cursor))

  return parts.map((part, index) => (
    <Fragment key={index}>{part}</Fragment>
  ))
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

function LiveClock() {
  const [currentTime, setCurrentTime] = useState(() => new Date())

  useEffect(() => {
    const intervalId = setInterval(() => setCurrentTime(new Date()), 1000)
    return () => clearInterval(intervalId)
  }, [])

  return (
    <time className="footer-time" dateTime={currentTime.toISOString()}>
      {currentTime.toLocaleString(undefined, {
        day: '2-digit',
        month: 'short',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: true,
      })}
    </time>
  )
}

function DetectionScore({ analysis, segments, isRemote }) {
  const classifiedSegments = isRemote
    ? segments.filter((segment) =>
      segment.label === 'ai-like' || segment.label === 'human-like'
    )
    : []
  const aiSentenceCount = segments.filter(
    (segment) => segment.label === 'ai-like'
  ).length
  const humanSentenceCount = segments.filter(
    (segment) => segment.label === 'human-like'
  ).length
  const uncertainSentenceCount = segments.filter(
    (segment) => segment.label === 'uncertain'
  ).length
  const remoteSignalShare = classifiedSegments.length
    ? Math.round(
      aiSentenceCount / classifiedSegments.length
      * 100
    )
    : null
  const score = isRemote
    ? remoteSignalShare
    : analysis.meanAiProbability === null
      ? null
      : Math.round(analysis.meanAiProbability * 100)

  const signalLabel =
    analysis.overallLabel === 'more-ai-like-signals'
      ? 'More AI-like signals'
      : analysis.overallLabel === 'more-human-like-signals'
        ? 'More human-like signals'
        : analysis.overallLabel === 'mixed-signals'
          ? 'Mixed signals'
          : 'Not enough text'

  const signalNote = isRemote
    ? classifiedSegments.length
          ? `${classifiedSegments.length} classified sentence labels · share, not confidence${uncertainSentenceCount ? ` · ${uncertainSentenceCount} uncertain excluded` : ''}`
          : 'No classifiable Gemini sentence labels were returned.'
    : score === null
          ? 'Add longer sentences to receive scores.'
          : `${analysis.analyzedSentenceCount} sentences analyzed · model signals, not certainty`

  return (
    <section
      className="detection-score-card"
          aria-label="AI and human text detection signals"
    >
      <div className="detection-score-copy">
        <p className="project-kicker">OVERALL MODEL SIGNAL</p>
        <h3>{signalLabel}</h3>
            <p>{signalNote}</p>
      </div>

          <div className="signal-meter-group">
            <SignalMeter
              type="ai"
              label="AI-like signal"
              score={score}
              detail={
                score === null
                  ? 'No AI-like score available'
                  : isRemote
                    ? `${aiSentenceCount} of ${classifiedSegments.length} classified`
                    : `${aiSentenceCount} sentences flagged AI-like`
              }
            />
            <SignalMeter
              type="human"
              label="Human-like signal"
              score={score === null ? null : 100 - score}
              detail={
                score === null
                  ? 'No human-like score available'
                  : isRemote
                    ? `${humanSentenceCount} of ${classifiedSegments.length} classified`
                    : `${humanSentenceCount} sentences flagged human-like`
              }
            />
      </div>
    </section>
  )
}

function SignalMeter({ type, label, score, detail }) {
  return (
    <article
          className={`signal-meter ${type}${score === null ? ' unavailable' : ''}`}
          role="meter"
          aria-label={`${label}: ${score === null ? 'unavailable' : `${score}%`}`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={score ?? undefined}
    >
          <div className="signal-meter-heading">
            <span>{label}</span>
            <strong>{score === null ? '—' : `${score}%`}</strong>
          </div>
          <div className="signal-meter-track" aria-hidden="true">
            <div
              className="signal-meter-fill"
              style={{ width: `${score ?? 0}%` }}
            />
          </div>
          <small>{detail}</small>
    </article>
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
  const [remoteStatus, setRemoteStatus] = useState('checking')
  const [providerMode, setProviderMode] = useState('local')
  const [localEngineStatus, setLocalEngineStatus] = useState('connecting')
  const providerModeRef = useRef('local')
  const localEngineReadyRef = useRef(false)
  const localHealthCheckRef = useRef(null)

  const ensureLocalEngineReady = useCallback(async (force = false) => {
    if (localEngineReadyRef.current && !force) return true
    if (localHealthCheckRef.current) return localHealthCheckRef.current

    const checkPromise = (async () => {
      const deadline = Date.now() + LOCAL_ENGINE_WAKE_TIMEOUT_MS
      let attempts = 0

      while (Date.now() < deadline) {
        if (providerModeRef.current !== 'local') return false

        const message = attempts === 0
          ? 'Connecting to Local NLP Engine...'
          : 'Waking up Local NLP Engine...'
        setLocalEngineStatus(attempts === 0 ? 'connecting' : 'waking')
        setBackendStatus('checking')
        setBackendMessage(message)

        const remaining = deadline - Date.now()
        try {
          const data = await apiRequest('/api/health', {
            signal: AbortSignal.timeout(
              Math.max(1, Math.min(LOCAL_HEALTH_REQUEST_TIMEOUT_MS, remaining))
            ),
          })

          const hasRemote = data.providers?.remote?.configured === true
          setRemoteStatus(
            data.providers?.remote?.configured === true
              ? 'configured'
              : data.providers?.remote?.configured === false
                ? 'not-configured'
                : 'offline'
          )

          if (providerModeRef.current === 'remote') {
            setBackendStatus(hasRemote ? 'online' : 'offline')
            setBackendMessage(
              hasRemote
                ? `Gemini API ready · ${data.providers.remote.model ?? 'configured'}`
                : 'Gemini API is not configured on the server.'
            )
          }

          if (data.providers?.local?.available === true) {
            localEngineReadyRef.current = true
            setLocalEngineStatus('ready')
            if (providerModeRef.current === 'local') {
              setBackendStatus('online')
              setBackendMessage('Local NLP Engine Ready')
            }
            return true
          }
        } catch {
          setRemoteStatus('offline')
          if (providerModeRef.current === 'local') {
            setLocalEngineStatus('waking')
            setBackendStatus('checking')
            setBackendMessage('Waking up Local NLP Engine...')
          }
        }

        if (providerModeRef.current !== 'local') return false

        attempts += 1
        const delay = Math.min(
          LOCAL_HEALTH_RETRY_INTERVAL_MS,
          deadline - Date.now()
        )
        if (delay <= 0) break
        await new Promise((resolve) => setTimeout(resolve, delay))
      }

      if (providerModeRef.current === 'local') {
        setLocalEngineStatus('failed')
        setBackendStatus('offline')
        setBackendMessage('Failed to connect. Please try again.')
      }
      return false
    })()

    localHealthCheckRef.current = checkPromise
    try {
      return await checkPromise
    } finally {
      if (localHealthCheckRef.current === checkPromise) {
        localHealthCheckRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    if (providerMode === 'local') {
      void ensureLocalEngineReady()
    }
  }, [ensureLocalEngineReady, providerMode])

  function selectProvider(mode) {
    providerModeRef.current = mode
    setProviderMode(mode)
    setError('')

    if (mode === 'local') {
      if (localEngineReadyRef.current) {
        setLocalEngineStatus('ready')
        setBackendStatus('online')
        setBackendMessage('Local NLP Engine Ready')
      } else {
        setLocalEngineStatus('connecting')
        setBackendStatus('checking')
        setBackendMessage('Connecting to Local NLP Engine...')
      }
    } else if (mode === 'remote') {
      setBackendStatus(
        remoteStatus === 'configured'
          ? 'online'
          : remoteStatus === 'not-configured' || remoteStatus === 'offline'
            ? 'offline'
            : 'checking'
      )
      setBackendMessage(
        remoteStatus === 'configured'
          ? 'Gemini API configured on the server.'
          : remoteStatus === 'not-configured'
            ? 'Gemini API is not configured on the server.'
            : remoteStatus === 'offline'
              ? 'Could not check Gemini API status.'
              : 'Checking Gemini API configuration...'
      )
    }
  }

  async function retryActiveEngine() {
    if (providerMode === 'local') {
      localEngineReadyRef.current = false
      setLocalEngineStatus('connecting')
      setBackendStatus('checking')
      setBackendMessage('Connecting to Local NLP Engine...')
      await ensureLocalEngineReady(true)
      return
    }

    setBackendStatus('checking')
    setBackendMessage('Checking Gemini API configuration...')
    try {
      const data = await apiRequest('/api/health', {
        signal: AbortSignal.timeout(LOCAL_HEALTH_REQUEST_TIMEOUT_MS),
      })
      const hasRemote = data.providers?.remote?.configured === true
      setRemoteStatus(
        data.providers?.remote?.configured === true
          ? 'configured'
          : data.providers?.remote?.configured === false
            ? 'not-configured'
            : 'offline'
      )
      setBackendStatus(hasRemote ? 'online' : 'offline')
      setBackendMessage(
        hasRemote
          ? `Gemini API ready · ${data.providers.remote.model ?? 'configured'}`
          : 'Gemini API is not configured on the server.'
      )
    } catch (healthError) {
      setRemoteStatus('offline')
      setBackendStatus('offline')
      setBackendMessage(healthError.message)
    }
  }

  async function humanizeText() {
    if (!text.trim() || isLoading) return
    if (providerMode === 'local' && !localEngineReadyRef.current) {
      setError('Local NLP Engine is not ready yet. Please wait and try again.')
      return
    }

    setIsLoading(true)
    setError('')
    setResult(null)
    setDetectorResult(null)
    setCopiedText('')
    setCopyError('')

    try {
      const data = await apiRequest('/api/humanize', {
        method: 'POST',
        body: JSON.stringify({ text, providerMode }),
      })

      if (!isHumanizeResponse(data)) {
        throw new Error(
          'The backend returned an incomplete humanization result. Check the API response format.'
        )
      }

      setResult(data)
      setBackendStatus('online')

      if (providerMode === 'local') {
        localEngineReadyRef.current = true
        setLocalEngineStatus('ready')
      } else {
        setRemoteStatus('configured')
      }

      setBackendMessage(
        data.provider === 'remote'
          ? 'Gemini rewrite · local analysis unavailable'
          : 'Local T5 paraphraser · spaCy · NLTK'
      )
    } catch (requestError) {
      const message = requestError instanceof Error
        ? requestError.message
        : 'The text could not be processed.'
      setError(message)

      if (providerMode === 'local' && isLocalEngineUnavailable(requestError)) {
        localEngineReadyRef.current = false
        setLocalEngineStatus('waking')
        setBackendStatus('checking')
        setBackendMessage('Local NLP Engine restarted. Reconnecting...')
        void ensureLocalEngineReady(true)
      } else if (providerMode === 'remote' && requestError.status === 503) {
        setRemoteStatus('not-configured')
        setBackendStatus('offline')
        setBackendMessage(message)
      } else if (providerMode === 'remote' && requestError.status >= 500) {
        setRemoteStatus('offline')
        setBackendStatus('offline')
        setBackendMessage(message)
      } else {
        setBackendStatus(
          providerMode === 'local' ? 'online' : 'offline'
        )
        setBackendMessage(message)
      }
    } finally {
      setIsLoading(false)
    }
  }

  async function detectText() {
    if (!text.trim() || isLoading) return
    if (providerMode === 'local' && !localEngineReadyRef.current) {
      setError('Local NLP Engine is not ready yet. Please wait and try again.')
      return
    }

    setIsLoading(true)
    setError('')
    setDetectorResult(null)
    setResult(null)
    setCopiedText('')
    setCopyError('')

    try {
      const data = await apiRequest('/api/detect', {
        method: 'POST',
        body: JSON.stringify({ text, providerMode }),
      })

      if (!isDetectionResponse(data)) {
        throw new Error(
          'The backend returned an incomplete detection result. Check the API response format.'
        )
      }

      setDetectorResult(data)
      setBackendStatus('online')

      if (providerMode === 'local') {
        localEngineReadyRef.current = true
        setLocalEngineStatus('ready')
      } else {
        setRemoteStatus('configured')
      }

      setBackendMessage(
        data.provider === 'remote'
          ? 'Gemini estimate · not a calibrated detector'
          : 'Local RoBERTa detector'
      )
    } catch (requestError) {
      const message = requestError instanceof Error
        ? requestError.message
        : 'The text could not be analyzed.'
      setError(message)

      if (providerMode === 'local' && isLocalEngineUnavailable(requestError)) {
        localEngineReadyRef.current = false
        setLocalEngineStatus('waking')
        setBackendStatus('checking')
        setBackendMessage('Local NLP Engine restarted. Reconnecting...')
        void ensureLocalEngineReady(true)
      } else if (providerMode === 'remote' && requestError.status === 503) {
        setRemoteStatus('not-configured')
        setBackendStatus('offline')
        setBackendMessage(message)
      } else if (providerMode === 'remote' && requestError.status >= 500) {
        setRemoteStatus('offline')
        setBackendStatus('offline')
        setBackendMessage(message)
      } else {
        setBackendStatus(
          providerMode === 'local' ? 'online' : 'offline'
        )
        setBackendMessage(message)
      }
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
      setCopyError(
        'Could not copy text. Check browser clipboard permissions and try again.'
      )
    }
  }

  const analysis = result?.analysis
  const wordCount = countWords(text)
  const localStatusTone = localEngineStatus === 'ready'
    ? 'online'
    : localEngineStatus === 'failed'
      ? 'offline'
      : 'checking'
  const localStatusMessage = localEngineStatus === 'connecting'
    ? 'Connecting to Local NLP Engine...'
    : localEngineStatus === 'waking'
      ? 'Waking up Local NLP Engine...'
      : localEngineStatus === 'failed'
        ? 'Failed to connect. Please try again.'
        : 'Local NLP Engine Ready'
  const geminiStatusTone = remoteStatus === 'configured'
    ? 'online'
    : remoteStatus === 'not-configured' || remoteStatus === 'offline'
      ? 'offline'
      : providerMode === 'remote'
        ? backendStatus
        : 'checking'
  const geminiStatusMessage = remoteStatus === 'configured'
    ? 'Configured on the server'
    : remoteStatus === 'not-configured'
      ? 'Not configured on the server'
      : remoteStatus === 'offline'
        ? providerMode === 'remote' && backendMessage
          ? backendMessage
          : 'Could not check Gemini API status'
        : providerMode === 'remote'
          ? backendMessage || 'Checking Gemini API configuration...'
          : 'Checking Gemini API configuration...'

  return (
    <div className="app-shell min-h-screen bg-slate-50 text-slate-800">
      <header className="site-header">
        <a
          className="project-brand"
          href="/"
          aria-label="Nexyn Text Humanization System home"
        >
          <span className="brand-icon">
            <Sparkles size={18} />
          </span>
          <span>
            Nexyn <strong>Text Humanization System</strong>
          </span>
        </a>

        <span className="header-signature" aria-label="MEHEDI">
          MEHEDI
        </span>

        <div className="service-statuses">
          <div className={`service-status ${localStatusTone}`} role="status">
            <span className="status-dot" />
            <div>
              <strong>Local NLP Server</strong>
              <small>{localStatusMessage}</small>
            </div>
            {providerMode === 'local' && localStatusTone === 'offline' && (
              <button
                type="button"
                className="retry-button"
                onClick={() => void retryActiveEngine()}
                aria-label="Retry Local NLP Server connection"
              >
                <RotateCcw size={15} />
              </button>
            )}
          </div>

          <div className={`service-status ${geminiStatusTone}`} role="status">
            <span className="status-dot" />
            <div>
              <strong>Gemini API</strong>
              <small>{geminiStatusMessage}</small>
            </div>
            {providerMode === 'remote' && geminiStatusTone === 'offline' && (
              <button
                type="button"
                className="retry-button"
                onClick={() => void retryActiveEngine()}
                aria-label="Retry Gemini API status check"
              >
                <RotateCcw size={15} />
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="main-content mx-auto">
        <section className="page-intro">
          <p className="project-kicker">
            DATA STRUCTURES &amp; ALGORITHMS PROJECT BY RAJESH SIR
          </p>

          <h1>
            Make your writing <span>clearer</span> with  <span>NEXYN THS.</span>
          </h1>

          <p className="intro-copy">
            Analyze repeated patterns, try sentence-level local paraphrases,
            and review every edit.
          </p>

          <p className="gemini-reliability-note">
            <AlertCircle size={15} aria-hidden="true" />
            <span>
              Gemini AI detection is a less reliable, uncalibrated estimate
              than Local NLP.
            </span>
          </p>
        </section>

        <nav className="mode-tabs" aria-label="AI engine">
          <button
            type="button"
            className={providerMode === 'local' ? 'active' : ''}
            aria-pressed={providerMode === 'local'}
            disabled={isLoading}
            onClick={() => selectProvider('local')}
          >
            Local NLP Engine
          </button>

          <button
            type="button"
            className={providerMode === 'remote' ? 'active' : ''}
            aria-pressed={providerMode === 'remote'}
            disabled={isLoading}
            onClick={() => selectProvider('remote')}
          >
            Gemini API
          </button>
        </nav>

        <nav className="mode-tabs" aria-label="Text tools">
          <button
            type="button"
            className={activePage === 'detect' ? 'active' : ''}
            aria-current={activePage === 'detect' ? 'page' : undefined}
            onClick={() => {
              setActivePage('detect')
              setError('')
            }}
          >
            AI text detection
          </button>

          <button
            type="button"
            className={activePage === 'humanize' ? 'active' : ''}
            aria-current={activePage === 'humanize' ? 'page' : undefined}
            onClick={() => {
              setActivePage('humanize')
              setError('')
            }}
          >
            Humanize text
          </button>
        </nav>

        <section className="input-card" aria-labelledby="input-heading">
          <div className="card-heading">
            <div>
              <h2 id="input-heading">
                {activePage === 'humanize'
                  ? 'Humanize your text'
                  : 'Check text for AI-like patterns'}
              </h2>

              <p>
                {activePage === 'humanize'
                  ? providerMode === 'local'
                    ? 'A local paraphrase model suggests sentence-level alternatives for review.'
                    : 'Gemini rewrites text while preserving its meaning.'
                  : providerMode === 'local'
                    ? 'The local detector classifies each long-enough sentence and marks its model estimate.'
                    : 'Gemini provides an uncalibrated AI-text estimate.'}
              </p>
            </div>
          </div>

          <p className="provider-note">
            {providerMode === 'local'
              ? 'Our NLP system runs on a free VPS server with only 500 MB of RAM, so processing may take some time. Local NLP is selected by default. If it fails, reaches its resource limits, or becomes unavailable, switch to Gemini AI manually. You can switch engines whenever you want.'
              : 'Gemini AI currently uses the free tier. Heavy usage may exhaust its limit. If the limit is reached, please wait before trying again. Thanks.'}
          </p>

          <label className="sr-only" htmlFor="source-text">
            {activePage === 'humanize'
              ? 'Text to humanize'
              : 'Text to check for AI patterns'}
          </label>

          <textarea
            id="source-text"
            className="source-textarea"
            placeholder={
              activePage === 'humanize'
                ? 'Paste or type your English text here...'
                : 'Paste the text you want to check here...'
            }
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
            <span>
              {wordCount} words <i /> {text.length.toLocaleString()} /{' '}
              {MAX_TEXT_LENGTH.toLocaleString()} characters
            </span>

            {text && (
              <button
                type="button"
                className="clear-button"
                onClick={clearText}
                disabled={isLoading}
              >
                Clear text
              </button>
            )}
          </div>

          <div className="submit-row">
            <button
              type="button"
              className="humanize-button"
              onClick={
                activePage === 'humanize' ? humanizeText : detectText
              }
              disabled={
                !text.trim()
                || isLoading
                || (providerMode === 'local' && localEngineStatus !== 'ready')
              }
            >
              {isLoading ? (
                <span className="spinner" aria-hidden="true" />
              ) : (
                <WandSparkles size={17} />
              )}

              {isLoading
                ? 'Processing text…'
                : activePage === 'humanize'
                  ? 'Humanize Text'
                  : 'Check for AI patterns'}
            </button>
          </div>

          {error && (
            <p className="error-message" role="alert">
              <AlertCircle size={16} /> {error}
            </p>
          )}
        </section>

        {isLoading && (
          <div className="processing-note" role="status">
            <span className="spinner" aria-hidden="true" />{' '}
            {activePage === 'humanize'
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

              <span className="result-count">
                <Check size={15} />{' '}
                {analysis
                  ? `${analysis.transformationCount} changes applied`
                  : 'Remote rewrite'}
              </span>
            </div>

            {!analysis && (
              <p className="method-note">
                Gemini rewrote this text because that engine was selected.
                Local NLP analysis and transformation details are not
                available for this result.
              </p>
            )}

            <div className="comparison-grid">
              <article className="text-result transformed-result">
                <div className="result-card-heading">
                  <div className="result-card-title">
                    <h3>Transformed text</h3>
                    <span>{countWords(result.transformedText)} words</span>
                  </div>

                  <button
                    type="button"
                    className="copy-button"
                    onClick={() =>
                      copyResult('transformed', result.transformedText)
                    }
                  >
                    {copiedText === 'transformed' ? (
                      <Check size={14} />
                    ) : (
                      <Copy size={14} />
                    )}
                    {copiedText === 'transformed' ? 'Copied' : 'Copy'}
                  </button>
                </div>

                <p className="result-text">{result.transformedText}</p>
              </article>

              <article className="text-result original-result">
                <div className="result-card-heading">
                  <div className="result-card-title">
                    <h3>Original text</h3>
                    <span>{countWords(text)} words</span>
                  </div>

                  <button
                    type="button"
                    className="copy-button"
                    onClick={() => copyResult('original', text)}
                  >
                    {copiedText === 'original' ? (
                      <Check size={14} />
                    ) : (
                      <Copy size={14} />
                    )}
                    {copiedText === 'original' ? 'Copied' : 'Copy'}
                  </button>
                </div>

                <p className="result-text">{text}</p>
              </article>
            </div>

            {copyError && (
              <p className="error-message copy-error" role="alert">
                <AlertCircle size={16} /> {copyError}
              </p>
            )}

            {analysis && analysis.transformationCount === 0 && (
              <p className="no-change-note">
                The local paraphrase model did not produce an alternative that
                passed its similarity and key-detail checks. The original
                wording is shown unchanged; review it manually or try a longer
                passage.
              </p>
            )}

            {analysis && (
              <section className="analysis-section">
                <div className="analysis-heading">
                  <div>
                    <h2>Text analysis</h2>
                    <p>
                      Results from spaCy, NLTK, and the custom DSA pipeline.
                    </p>
                  </div>
                </div>

                <div className="metrics-grid">
                  <Metric
                    label="Words"
                    value={analysis.wordCount}
                    note={`${analysis.characterCount} characters`}
                  />
                  <Metric label="Sentences" value={analysis.sentenceCount} />
                  <Metric
                    label="Word edit distance"
                    value={analysis.editDistance}
                    note="Levenshtein · word tokens"
                  />
                  <Metric
                    label="Passive sentences"
                    value={analysis.passiveSentenceCount}
                    note="spaCy dependency parse"
                  />
                  <Metric
                    label="Vector similarity"
                    value={
                      analysis.semanticSimilarity === null
                        ? 'N/A'
                        : analysis.semanticSimilarity.toFixed(3)
                    }
                    note="spaCy static-vector cosine"
                  />
                  <Metric
                    label="Flesch readability"
                    value={analysis.readabilityBefore ?? 'N/A'}
                    note="Original text · 0–100"
                  />
                  <Metric
                    label="Flesch readability"
                    value={analysis.readabilityAfter ?? 'N/A'}
                    note="Transformed text · 0–100"
                  />
                </div>

                <div className="analysis-grid">
                  <ResultList
                    title="Repeated words"
                    items={analysis.repeatedWords}
                    emptyMessage="No repeated content words found."
                    renderItem={(item) => (
                      <li key={item.word}>
                        <span>{item.word}</span>
                        <b>{item.count}×</b>
                      </li>
                    )}
                  />

                  <ResultList
                    title="Repeated phrases"
                    items={analysis.repeatedPhrases}
                    emptyMessage="No repeated 2–4 word phrases found."
                    renderItem={(item) => (
                      <li key={item.phrase}>
                        <span>“{item.phrase}”</span>
                        <b>{item.count}×</b>
                      </li>
                    )}
                  />

                  <ResultList
                    title="Applied transformations"
                    items={result.changes}
                    emptyMessage="No rule-based edit was safe to apply."
                    renderItem={(item, index) => (
                      <li
                        className="change-item"
                        key={`${item.before}-${index}`}
                      >
                        <span>
                          <del>{item.before}</del>
                          <b className="change-arrow"> → </b>
                          <strong>{item.after}</strong>
                          <small>{item.reason}</small>
                        </span>
                      </li>
                    )}
                  />

                  <ResultList
                    title="Part-of-speech tags"
                    items={analysis.partOfSpeech.slice(0, 7)}
                    emptyMessage="No POS tags were returned."
                    renderItem={(item) => (
                      <li key={item.tag}>
                        <span>{item.tag}</span>
                        <b>{item.count}</b>
                      </li>
                    )}
                  />

                  <ResultList
                    title="Related sentence pairs"
                    items={analysis.sentenceRelationships}
                    emptyMessage="No sentence pairs shared enough content words."
                    renderItem={(item) => (
                      <li
                        key={`${item.sentenceA}-${item.sentenceB}`}
                      >
                        <span>
                          Sentence {item.sentenceA} ↔ {item.sentenceB}
                        </span>
                        <b>{item.similarity.toFixed(2)}</b>
                      </li>
                    )}
                  />

                  <ResultList
                    title="Ranked improvement candidates"
                    items={analysis.potentialImprovements}
                    emptyMessage="No supported improvement candidates were found."
                    renderItem={(item, index) => (
                      <li
                        className="change-item"
                        key={`${item.before}-${index}`}
                      >
                        <span>
                          <del>{item.before}</del>
                          <b className="change-arrow"> → </b>
                          <strong>{item.after}</strong>
                          <small>
                            {item.reason} · priority {item.priority}
                          </small>
                        </span>
                      </li>
                    )}
                  />
                </div>

                <p className="method-note">
                  Similarity is cosine similarity between averaged spaCy
                  word vectors, not a guarantee of preserved meaning. Review
                  every edit for context, grammar, facts, and citations. No
                  AI-detector scores are generated.
                </p>
              </section>
            )}
          </section>
        )}

        {activePage === 'detect' && detectorResult && (
          <section
            className="results-section detection-results"
            aria-live="polite"
          >
            <div className="results-heading">
              <div>
                <p className="project-kicker">
                  {detectorResult.provider === 'remote'
                    ? 'REMOTE MODEL ESTIMATE'
                    : 'LOCAL MODEL ANALYSIS'}
                </p>
                <h2>AI text pattern results</h2>
              </div>
            </div>

            <DetectionScore
              analysis={detectorResult.analysis}
              segments={detectorResult.segments}
              isRemote={detectorResult.provider === 'remote'}
            />

            <article className="detector-output">
              <div className="result-card-heading">
                <h3>Sentence-by-sentence highlights</h3>
                <span>
                  {detectorResult.analysis.analyzedSentenceCount} analyzed ·{' '}
                  {detectorResult.analysis.skippedShortSentenceCount} too short
                </span>
              </div>

              {detectorResult.analysis.overallLabel ===
              'insufficient-text' ? (
                <p className="muted-copy">
                  There are no sentences long enough for this model to assess.
                  Add more text and try again.
                </p>
              ) : (
                <p className="detector-highlighted-text">
                  {renderDetectionHighlights(
                    detectorResult.originalText,
                    detectorResult.segments
                  )}
                </p>
              )}

              <div className="detector-legend" aria-label="Highlight legend">
                <span>
                  <i className="ai-like" /> AI-like model signal
                </span>
                <span>
                  <i className="human-like" /> Human-like model signal
                </span>
                <span>
                  <i className="uncertain" /> Uncertain / short sentence
                </span>
              </div>

              {detectorResult.provider === 'remote' && (
                <p className="method-note">
                  {detectorResult.analysis.modelTrainingScope} No calibrated
                  probability score is available for this result.
                </p>
              )}
            </article>

            <section className="analysis-section">
              <div className="analysis-heading">
                <div>
                  <h2>Detection analysis</h2>
                  <p>{detectorResult.analysis.model}</p>
                </div>
              </div>

              <div className="metrics-grid detection-metrics">
                <Metric
                  label="Sentences"
                  value={detectorResult.analysis.sentenceCount}
                />
                <Metric
                  label="Analyzed"
                  value={detectorResult.analysis.analyzedSentenceCount}
                  note="At least 6 words per sentence"
                />
                <Metric
                  label="Short / skipped"
                  value={detectorResult.analysis.skippedShortSentenceCount}
                />
              </div>
            </section>
          </section>
        )}
      </main>

      <footer className="site-footer">
        <span className="footer-brand">
          <Copyright size={13} aria-hidden="true" />
          <span>Nexyn Text Humanization System</span>
          <LiveClock />
        </span>
        <span className="footer-mark" role="img" aria-label="N logo">
          N
        </span>
        <span className="footer-creator">
          Created by :{' '}
          <a href="https://astermehedi.netlify.app">
            MD MEHEDI HASSAH
          </a>
        </span>
      </footer>
    </div>
  )
}

export default App
