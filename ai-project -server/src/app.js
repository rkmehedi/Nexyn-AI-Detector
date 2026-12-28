import express from 'express'
import { validateTextPayload } from './validation.js'

function readJsonResponse(response) {
  return response.text().then((text) => {
    try {
      return JSON.parse(text)
    } catch (error) {
      throw new Error('NLP engine returned invalid JSON.', { cause: error })
    }
  })
}

export function createApp({
  nlpEngineUrl = process.env.NLP_ENGINE_URL ?? 'http://127.0.0.1:5002/process',
} = {}) {
  const app = express()
  const detectEngineUrl = new URL('/detect', nlpEngineUrl).toString()
  app.disable('x-powered-by')
  app.use(express.json({ limit: '64kb' }))

  app.get('/api/health', async (_request, response) => {
    try {
      const healthUrl = new URL('/health', nlpEngineUrl)
      const engineResponse = await fetch(healthUrl, {
        signal: AbortSignal.timeout(2500),
      })
      if (!engineResponse.ok) {
        response.status(503).json({ status: 'unavailable', service: 'nlp-engine' })
        return
      }
      const engine = await readJsonResponse(engineResponse)
      response.json({ status: 'ok', engine })
    } catch (error) {
      console.error(`NLP health check failed: ${error.message}`)
      response.status(503).json({
        status: 'unavailable',
        error: 'Start the local Python NLP engine and try again.',
      })
    }
  })

  async function forwardToNlpEngine(request, response, engineUrl) {
    const validationError = validateTextPayload(request.body)
    if (validationError) {
      response.status(400).json({ error: validationError })
      return
    }

    try {
      const engineResponse = await fetch(engineUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: request.body.text }),
        signal: AbortSignal.timeout(180000),
      })
      const result = await readJsonResponse(engineResponse)
      if (!engineResponse.ok) {
        response.status(engineResponse.status === 400 ? 400 : 502).json({
          error: result.error ?? 'The local NLP engine rejected the request.',
        })
        return
      }
      response.json(result)
    } catch (error) {
      console.error(`NLP processing request failed: ${error.message}`)
      if (error.name === 'TimeoutError') {
        response.status(504).json({ error: 'The NLP engine took too long to respond.' })
        return
      }
      response.status(503).json({
        error: 'The local NLP engine is unavailable. Start it and try again.',
      })
    }
  }

  app.post('/api/humanize', (request, response) => {
    return forwardToNlpEngine(request, response, nlpEngineUrl)
  })

  app.post('/api/detect', (request, response) => {
    return forwardToNlpEngine(request, response, detectEngineUrl)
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
