import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { createServer } from 'node:http'
import { createApp } from '../src/app.js'

let nlpServer
let nlpEngineUrl

before(async () => {
  nlpServer = createServer(async (request, response) => {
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

test('valid text is forwarded to the local NLP engine', async () => {
  await withApi(async (baseUrl) => {
    const response = await fetch(`${baseUrl}/api/humanize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: 'In order to write clearly.' }),
    })
    const result = await response.json()
    assert.equal(response.status, 200)
    assert.equal(result.transformedText, 'to write clearly.')
    assert.equal(result.analysis.wordCount, 5)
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
