import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { createServer } from 'node:http'
import { createApp } from '../src/app.js'

let nlpServer
let nlpEngineUrl

before(async () => {
  nlpServer = createServer(async (request, response) => {
    if (request.method === 'GET' && request.url === '/health') {
      response.writeHead(200, { 'Content-Type': 'application/json' })
      response.end(JSON.stringify({ status: 'ok', engine: 'test NLP' }))
      return
    }
    const chunks = []
    for await (const chunk of request) chunks.push(chunk)
    const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'))
    response.writeHead(200, { 'Content-Type': 'application/json' })
    if (request.url === '/detect') {
      response.end(JSON.stringify({
        originalText: payload.text,
        segments: [{
          start: 0,
          end: payload.text.length,
          text: payload.text,
          label: 'uncertain',
          aiProbability: 0.5,
        }],
        analysis: {
          sentenceCount: 1,
          analyzedSentenceCount: 1,
          skippedShortSentenceCount: 0,
          meanAiProbability: 0.5,
          overallLabel: 'mixed-signals',
          modelTrainingScope: 'GPT-2-era text',
        },
      }))
      return
    }
    response.end(JSON.stringify({
      originalText: payload.text,
      transformedText: payload.text.replace(/in order to/i, 'to'),
      changes: [],
      analysis: { wordCount: payload.text.split(/\s+/).length },
    }))
  })
  await new Promise((resolve) => nlpServer.listen(0, '127.0.0.1', resolve))
  nlpEngineUrl = `http://127.0.0.1:${nlpServer.address().port}/process`
})

after(async () => {
  await new Promise((resolve, reject) => {
    nlpServer.close((error) => error ? reject(error) : resolve())
  })
})

async function withApi(callback, options = {}) {
  const app = createApp({ nlpEngineUrl, ...options })
  const server = app.listen(0, '127.0.0.1')
  await new Promise((resolve) => server.once('listening', resolve))
  try {
    return await callback(`http://127.0.0.1:${server.address().port}`)
  } finally {
    await new Promise((resolve, reject) => {
      server.close((error) => error ? reject(error) : resolve())
    })
  }
}

test('CORS allows only the configured Netlify origin and answers preflight requests', async () => {
  await withApi(async (baseUrl) => {
    const healthResponse = await fetch(`${baseUrl}/api/health`, {
      headers: { Origin: 'https://mehediths.netlify.app' },
    })
    assert.equal(healthResponse.status, 200)
    assert.equal(healthResponse.headers.get('access-control-allow-origin'), 'https://mehediths.netlify.app')
    assert.match(healthResponse.headers.get('vary'), /Origin/)

    const preflightResponse = await fetch(`${baseUrl}/api/humanize`, {
      method: 'OPTIONS',
      headers: {
        Origin: 'https://mehediths.netlify.app',
        'Access-Control-Request-Method': 'POST',
        'Access-Control-Request-Headers': 'content-type',
      },
    })
    assert.equal(preflightResponse.status, 204)
    assert.equal(preflightResponse.headers.get('access-control-allow-methods'), 'GET, HEAD, POST, OPTIONS')
    assert.equal(preflightResponse.headers.get('access-control-allow-headers'), 'Content-Type')

    const disallowedResponse = await fetch(`${baseUrl}/api/health`, {
      headers: { Origin: 'https://unexpected.example' },
    })
    assert.equal(disallowedResponse.status, 403)
    assert.equal(disallowedResponse.headers.get('access-control-allow-origin'), null)
  }, { corsOrigin: 'https://mehediths.netlify.app' })
})

test('public health route supports GET and HEAD without probing the NLP engine', async () => {
  await withApi(async (baseUrl) => {
    const getResponse = await fetch(`${baseUrl}/health`)
    assert.equal(getResponse.status, 200)
    assert.deepEqual(await getResponse.json(), {
      status: 'ok',
      service: 'NLP Engine',
    })

    const headResponse = await fetch(`${baseUrl}/health`, { method: 'HEAD' })
    assert.equal(headResponse.status, 200)
    assert.equal(await headResponse.text(), '')
  })
})

test('unset CORS configuration preserves local Vite proxy requests', async () => {
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/humanize`, {
      method: 'POST',
      headers: {
        Origin: 'http://localhost:5173',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ text: 'Local requests still reach the NLP service.' }),
    })
    assert.equal(response.status, 200)
    assert.equal((await response.json()).provider, 'local')
  })
})

test('valid text is forwarded to the local NLP engine', async () => {
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/humanize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: 'In order to write clearly.' }),
    })
    const result = await response.json()
    assert.equal(response.status, 200)
    assert.equal(result.provider, 'local')
    assert.equal(result.transformedText, 'to write clearly.')
    assert.equal(result.analysis.wordCount, 5)
  })
})

test('automatic mode falls back to Gemini when local processing is unavailable', async () => {
  let apiRequest
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/humanize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: 'A clear sentence to rewrite.', providerMode: 'auto' }),
    })
    const result = await response.json()
    assert.equal(response.status, 200)
    assert.equal(result.provider, 'remote')
    assert.equal(result.transformedText, 'A clearer sentence to rewrite.')
    assert.equal(result.analysis, null)
    assert.equal(apiRequest.headers.get('x-goog-api-key'), 'gemini-test-key')
    assert.equal(apiRequest.payload.generationConfig.temperature, 0.2)
    const healthResponse = await fetch(`${baseUrl}/api/health`)
    const health = await healthResponse.json()
    assert.equal(health.providers.remote.configured, true)
    assert.equal(health.providers.remote.provider, 'gemini')
    assert.equal(JSON.stringify(health).includes('gemini-test-key'), false)
  }, {
    nlpEngineUrl: 'http://127.0.0.1:1/process',
    geminiApiKey: 'gemini-test-key',
    geminiModel: 'gemini-test-model',
    remoteFetch: async (url, options) => {
      apiRequest = { url, headers: new Headers(options.headers), payload: JSON.parse(options.body) }
      return Response.json({
        candidates: [{ content: { parts: [{ text: 'A clearer sentence to rewrite.' }] } }],
      })
    },
  })
})

test('Gemini API only bypasses an available local engine', async () => {
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/humanize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: 'Use the selected remote provider.', providerMode: 'remote' }),
    })
    assert.equal(response.status, 200)
    assert.equal((await response.json()).provider, 'remote')
  }, {
    geminiApiKey: 'gemini-test-key',
    geminiModel: 'gemini-test-model',
    remoteFetch: async () => Response.json({
      candidates: [{ content: { parts: [{ text: 'Use the chosen Gemini provider.' }] } }],
    }),
  })
})

test('Gemini API mode uses native generateContent authentication and response format', async () => {
  let apiRequest
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: 'A thoughtful writer explains ideas with clarity and purpose.',
        providerMode: 'remote',
      }),
    })
    const result = await response.json()
    assert.equal(response.status, 200)
    assert.equal(result.provider, 'remote')
    assert.equal(result.remoteProvider, 'gemini')
    assert.equal(result.analysis.meanAiProbability, null)
    assert.equal(apiRequest.url, 'https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent')
    assert.equal(apiRequest.headers.get('x-goog-api-key'), 'gemini-secret')
    assert.equal(apiRequest.headers.has('authorization'), false)
    assert.equal(apiRequest.payload.generationConfig.responseMimeType, 'application/json')
  }, {
    nlpEngineUrl: 'http://127.0.0.1:1/process',
    geminiApiKey: 'gemini-secret',
    geminiModel: 'gemini-test',
    remoteFetch: async (url, options) => {
      apiRequest = {
        url: String(url),
        headers: new Headers(options.headers),
        payload: JSON.parse(options.body),
      }
      return Response.json({
        candidates: [{
          content: { parts: [{ text: '{"labels":[{"index":0,"label":"uncertain"}]}' }] },
        }],
      })
    },
  })
})

test('Gemini HTTP errors include the selected model and provider message', async () => {
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/humanize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: 'Report a provider model configuration error clearly.',
        providerMode: 'remote',
      }),
    })
    const result = await response.json()
    assert.equal(response.status, 502)
    assert.match(result.error, /gemini-3\.5-flash-litecd/)
    assert.match(result.error, /HTTP 404/)
    assert.match(result.error, /model was not found/)
  }, {
    geminiApiKey: 'gemini-test-key',
    geminiModel: 'gemini-3.5-flash-litecd',
    remoteFetch: async () => Response.json({
      error: { message: 'The requested model was not found.' },
    }, { status: 404 }),
  })
})

test('non-JSON NLP gateway responses preserve their HTTP and content-type details', async () => {
  const upstream = createServer((_request, response) => {
    response.writeHead(502, { 'Content-Type': 'text/html' })
    response.end('<html>Render gateway unavailable</html>')
  })
  await new Promise((resolve) => upstream.listen(0, '127.0.0.1', resolve))
  const upstreamUrl = `http://127.0.0.1:${upstream.address().port}/process`
  const apiServer = createApp({ nlpEngineUrl: upstreamUrl }).listen(0, '127.0.0.1')
  await new Promise((resolve) => apiServer.once('listening', resolve))

  try {
    const response = await fetch(
      `http://127.0.0.1:${apiServer.address().port}/api/humanize`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: 'Report an upstream server restart with useful details.',
          providerMode: 'local',
        }),
      },
    )
    assert.equal(response.status, 502)
    assert.deepEqual(await response.json(), {
      error: 'NLP engine returned invalid JSON (HTTP 502; content type text/html).',
    })
  } finally {
    await Promise.all([
      new Promise((resolve, reject) => {
        apiServer.close((error) => error ? reject(error) : resolve())
      }),
      new Promise((resolve, reject) => {
        upstream.close((error) => error ? reject(error) : resolve())
      }),
    ])
  }
})

test('Local only does not fall back to the configured Gemini API', async () => {
  let remoteCalls = 0
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/humanize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: 'Keep this request on the local engine.', providerMode: 'local' }),
    })
    assert.equal(response.status, 503)
    assert.equal(remoteCalls, 0)
  }, {
    nlpEngineUrl: 'http://127.0.0.1:1/process',
    geminiApiKey: 'gemini-test-key',
    geminiModel: 'gemini-test-model',
    remoteFetch: async () => {
      remoteCalls += 1
      return Response.json({
        candidates: [{ content: { parts: [{ text: 'Should not run.' }] } }],
      })
    },
  })
})

test('remote detection is marked as an uncalibrated estimate without probability scores', async () => {
  const originalText = 'A thoughtful writer explains ideas with clarity and purpose.\nAnother sentence is also fairly long.'
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: originalText, providerMode: 'remote' }),
    })
    const result = await response.json()
    assert.equal(response.status, 200)
    assert.equal(result.provider, 'remote')
    assert.equal(result.originalText, originalText)
    assert.equal(result.segments[0].label, 'ai-like')
    assert.equal(result.segments[0].aiProbability, null)
    assert.match(result.analysis.modelTrainingScope, /Unvalidated/)
  }, {
    nlpEngineUrl: 'http://127.0.0.1:1/process',
    geminiApiKey: 'gemini-test-key',
    geminiModel: 'gemini-test-model',
    remoteFetch: async () => Response.json({
      candidates: [{
        content: {
          parts: [{
            text: '{"labels":[{"index":0,"label":"ai-like"},{"index":1,"label":"uncertain"}]}',
          }],
        },
      }],
    }),
  })
})

test('empty text is rejected before contacting the engine', async () => {
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/humanize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: '   ' }),
    })
    assert.equal(response.status, 400)
    assert.match((await response.json()).error, /Enter text/)
  })
})

test('AI-pattern detection is forwarded to the local detector route', async () => {
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: 'A sentence long enough to inspect locally.' }),
    })
    const result = await response.json()
    assert.equal(response.status, 200)
    assert.equal(result.analysis.overallLabel, 'mixed-signals')
    assert.equal(result.segments[0].label, 'uncertain')
  })
})

test('non-string and oversized input are rejected', async () => {
  await withApi(async (baseUrl) => {
    for (const text of [42, 'x'.repeat(15001)]) {
      const response = await fetch(`${baseUrl}/api/humanize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      })
      assert.equal(response.status, 400)
    }
  })
})
