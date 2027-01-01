import express from 'express'
import { validateTextPayload } from './validation.js'

const REMOTE_TIMEOUT_MS = 60000
const MIN_DETECTION_WORDS = 6

async function readJsonResponse(response, source = 'Upstream service') {
  const text = await response.text()
  try {
    return JSON.parse(text)
  } catch (error) {
    const contentType = response.headers.get('content-type') ?? 'unknown content type'
    const parseError = new Error(
      `${source} returned invalid JSON (HTTP ${response.status}; content type ${contentType}).`,
      { cause: error },
    )
    parseError.status = response.ok ? 502 : response.status
    throw parseError
  }
}

function wordCount(text) {
  return (text.match(/\p{L}+/gu) ?? []).length
}

function splitSentences(text) {
  const sentences = []
  const pattern = /[^.!?]+(?:[.!?]+(?=\s|$)|$)/gu
  for (const match of text.matchAll(pattern)) {
    const raw = match[0]
    const leadingWhitespace = raw.length - raw.trimStart().length
    const sentence = raw.trim()
    if (sentence) {
      const start = match.index + leadingWhitespace
      sentences.push({ text: sentence, start, end: start + sentence.length })
    }
  }
  return sentences
}

function parseRemoteDetection(content, originalText, sentences, model) {
  let result
  try {
    result = JSON.parse(content.replace(/^```(?:json)?\s*|\s*```$/gu, ''))
  } catch (error) {
    throw new Error('Remote model returned invalid detection JSON.', { cause: error })
  }
  if (!Array.isArray(result?.labels)) {
    throw new Error('Remote model returned an incomplete detection response.')
  }

  const eligibleIndices = sentences
    .map((sentence, index) => wordCount(sentence.text) >= MIN_DETECTION_WORDS ? index : -1)
    .filter((index) => index >= 0)
  const labels = new Map()
  for (const item of result.labels) {
    if (
      !Number.isInteger(item?.index)
      || !eligibleIndices.includes(item.index)
      || !['ai-like', 'human-like', 'uncertain'].includes(item.label)
      || labels.has(item.index)
    ) {
      throw new Error('Remote model returned invalid sentence labels.')
    }
    labels.set(item.index, item.label)
  }
  if (labels.size !== eligibleIndices.length) {
    throw new Error('Remote model did not classify every eligible sentence.')
  }

  const segments = sentences.map((sentence, index) => ({
    ...sentence,
    label: labels.get(index) ?? 'uncertain',
    aiProbability: null,
  }))
  const aiCount = [...labels.values()].filter((label) => label === 'ai-like').length
  const humanCount = [...labels.values()].filter((label) => label === 'human-like').length
  const overallLabel = eligibleIndices.length === 0
    ? 'insufficient-text'
    : aiCount > humanCount
      ? 'more-ai-like-signals'
      : humanCount > aiCount
        ? 'more-human-like-signals'
        : 'mixed-signals'

  return {
    originalText,
    segments,
    analysis: {
      sentenceCount: sentences.length,
      analyzedSentenceCount: eligibleIndices.length,
      skippedShortSentenceCount: sentences.length - eligibleIndices.length,
      meanAiProbability: null,
      overallLabel,
      model: `Gemini estimate · ${model}`,
      modelTrainingScope: 'Unvalidated language-model estimate, not a calibrated AI-text detector or proof of authorship.',
      minimumWordsPerSentence: MIN_DETECTION_WORDS,
    },
    provider: 'remote',
    remoteProvider: 'gemini',
  }
}

function parseCorsOrigins(value) {
  return new Set((value ?? '')
    .split(',')
    .map((origin) => origin.trim())
    .filter(Boolean)
    .map((origin) => {
      let parsed
      try {
        parsed = new URL(origin)
      } catch (error) {
        throw new Error('CORS_ORIGIN must contain valid HTTP(S) origins.', { cause: error })
      }
      if (
        !['http:', 'https:'].includes(parsed.protocol)
        || parsed.username
        || parsed.password
        || parsed.pathname !== '/'
        || parsed.search
        || parsed.hash
      ) {
        throw new Error('CORS_ORIGIN must contain HTTP(S) origins without paths or credentials.')
      }
      return parsed.origin
    }))
}

export function createApp({
  nlpEngineUrl = process.env.NLP_ENGINE_URL ?? 'http://127.0.0.1:5002/process',
  corsOrigin = process.env.CORS_ORIGIN,
  geminiApiKey = process.env.GEMINI_API_KEY,
  geminiModel = process.env.GEMINI_MODEL ?? 'gemini-3.5-flash-lite',
  remoteFetch = fetch,
} = {}) {
  const app = express()
  const detectEngineUrl = new URL('/detect', nlpEngineUrl).toString()
  const remoteConfigured = Boolean(geminiApiKey && geminiModel)
  const allowedOrigins = parseCorsOrigins(corsOrigin)
  app.disable('x-powered-by')
  app.use((request, response, next) => {
    const origin = request.get('Origin')
    if (allowedOrigins.size && origin) {
      if (!allowedOrigins.has(origin)) {
        response.status(403).json({ error: 'Origin is not allowed.' })
        return
      }
      response.setHeader('Access-Control-Allow-Origin', origin)
      response.vary('Origin')
    }
    if (request.method === 'OPTIONS') {
      if (allowedOrigins.size && origin && allowedOrigins.has(origin)) {
        response.setHeader('Access-Control-Allow-Methods', 'GET, HEAD, POST, OPTIONS')
        response.setHeader('Access-Control-Allow-Headers', 'Content-Type')
        response.setHeader('Access-Control-Max-Age', '600')
      }
      response.status(204).end()
      return
    }
    next()
  })
  app.use(express.json({ limit: '64kb' }))

  app.get('/health', (_request, response) => {
    response.status(200).json({ status: 'ok', service: 'NLP Engine' })
  })

  app.head('/health', (_request, response) => {
    response.status(200).end()
  })

  app.get('/api/health', async (_request, response) => {
    let engine = null
    try {
      const healthUrl = new URL('/health', nlpEngineUrl)
      const engineResponse = await fetch(healthUrl, {
        signal: AbortSignal.timeout(2500),
      })
      if (engineResponse.ok) {
        engine = await readJsonResponse(engineResponse)
      }
    } catch (error) {
      console.error(`NLP health check failed: ${error.message}`)
    }
    response.json({
      status: engine || remoteConfigured ? 'ok' : 'unavailable',
      engine,
      providers: {
        local: { available: Boolean(engine) },
        remote: {
          configured: remoteConfigured,
          provider: remoteConfigured ? 'gemini' : null,
          model: remoteConfigured ? geminiModel : null,
        },
      },
    })
  })

  async function requestNlpEngine(text, engineUrl) {
    const engineResponse = await fetch(engineUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
      signal: AbortSignal.timeout(180000),
    })
    const result = await readJsonResponse(engineResponse, 'NLP engine')
    if (!engineResponse.ok) {
      const error = new Error(result.error ?? 'The local NLP engine rejected the request.')
      error.status = engineResponse.status
      throw error
    }
    return result
  }

  async function requestRemoteModel(messages, jsonResponse = false) {
    if (!remoteConfigured) {
      const error = new Error('Gemini API is not configured on the server.')
      error.status = 503
      throw error
    }

    const systemInstruction = messages
      .filter((message) => message.role === 'system')
      .map((message) => message.content)
      .join('\n\n')
    const apiUrl = new URL(
      `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(geminiModel)}:generateContent`,
    )
    const apiResponse = await remoteFetch(apiUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-goog-api-key': geminiApiKey,
      },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: systemInstruction }] },
        contents: messages
          .filter((message) => message.role !== 'system')
          .map((message) => ({ role: 'user', parts: [{ text: message.content }] })),
        generationConfig: {
          temperature: 0.2,
          ...(jsonResponse ? { responseMimeType: 'application/json' } : {}),
        },
      }),
      signal: AbortSignal.timeout(REMOTE_TIMEOUT_MS),
    })
    const result = await readJsonResponse(apiResponse, 'Gemini API')
    if (!apiResponse.ok) {
      const providerMessage = typeof result?.error?.message === 'string'
        ? ` ${result.error.message}`
        : ''
      const error = new Error(
        `Gemini API request for model "${geminiModel}" failed with HTTP ${apiResponse.status}.${providerMessage}`,
      )
      error.status = 502
      throw error
    }
    const content = result?.candidates?.[0]?.content?.parts
      ?.map((part) => part.text)
      .filter((part) => typeof part === 'string')
      .join('')
    if (typeof content !== 'string' || !content.trim()) {
      throw new Error('Gemini API returned an empty model response.')
    }
    return content.trim()
  }

  async function runRemote(text, operation) {
    if (operation === 'humanize') {
      const transformedText = await requestRemoteModel([
        {
          role: 'system',
          content: 'Rewrite the supplied English text for clarity while preserving its meaning, facts, and citations. Return only the rewritten text, without commentary or quotation marks.',
        },
        { role: 'user', content: text },
      ])
      return {
        originalText: text,
        transformedText,
        changes: [],
        analysis: null,
        provider: 'remote',
        remoteProvider: 'gemini',
      }
    }

    const sentences = splitSentences(text)
    const eligible = sentences
      .map((sentence, index) => ({ ...sentence, index }))
      .filter((sentence) => wordCount(sentence.text) >= MIN_DETECTION_WORDS)
    if (!eligible.length) {
      return parseRemoteDetection('{"labels":[]}', text, sentences, geminiModel)
    }
    const content = await requestRemoteModel([
      {
        role: 'system',
        content: 'Assess sentence style only as a weak, unvalidated language-model estimate. You are not a calibrated AI-text detector. Return only JSON in the form {"labels":[{"index":0,"label":"uncertain"}]}. Include every supplied index exactly once. label must be ai-like, human-like, or uncertain. Do not include probabilities or explanations.',
      },
      {
        role: 'user',
        content: JSON.stringify(eligible.map(({ index, text: sentence }) => ({ index, text: sentence }))),
      },
    ], true)
    return parseRemoteDetection(content, text, sentences, geminiModel)
  }

  async function processRequest(request, response, engineUrl, operation) {
    const validationError = validateTextPayload(request.body)
    if (validationError) {
      response.status(400).json({ error: validationError })
      return
    }

    const mode = request.body.providerMode ?? 'auto'
    if (!['auto', 'local', 'remote'].includes(mode)) {
      response.status(400).json({ error: 'providerMode must be auto, local, or remote.' })
      return
    }

    if (mode === 'remote') {
      try {
        response.json(await runRemote(request.body.text, operation))
      } catch (error) {
        console.error(`Remote ${operation} request failed: ${error.message}`)
        response.status(error.status ?? 502).json({ error: error.message })
      }
      return
    }

    try {
      const result = await requestNlpEngine(request.body.text, engineUrl)
      response.json({ ...result, provider: 'local' })
    } catch (error) {
      console.error(`Local ${operation} request failed: ${error.message}`)
      if (mode === 'local' || (error.status && error.status < 500)) {
        response.status(error.status ?? 503).json({ error: error.message })
        return
      }
      if (!remoteConfigured) {
        if (error.name === 'TimeoutError') {
          response.status(504).json({ error: 'The local NLP engine took too long to respond.' })
          return
        }
        response.status(503).json({
          error: 'The local NLP engine is unavailable and Gemini API is not configured.',
        })
        return
      }
      try {
        response.json(await runRemote(request.body.text, operation))
      } catch (remoteError) {
        console.error(`Gemini ${operation} fallback failed: ${remoteError.message}`)
        response.status(remoteError.status ?? 502).json({ error: remoteError.message })
      }
    }
  }

  app.post('/api/humanize', (request, response) => {
    return processRequest(request, response, nlpEngineUrl, 'humanize')
  })

  app.post('/api/detect', (request, response) => {
    return processRequest(request, response, detectEngineUrl, 'detect')
  })

  app.use((error, _request, response, next) => {
    if (response.headersSent) {
      next(error)
      return
    }
    if (error.type === 'entity.too.large') {
      response.status(413).json({ error: 'Request body is too large.' })
      return
    }
    if (error instanceof SyntaxError && 'body' in error) {
      response.status(400).json({ error: 'Request body must contain valid JSON.' })
      return
    }
    console.error(`Express request failed: ${error.message}`)
    response.status(500).json({ error: 'The API could not process this request.' })
  })

  return app
}
