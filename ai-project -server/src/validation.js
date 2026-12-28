export const MAX_TEXT_LENGTH = 15000

export function validateTextPayload(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return 'Request body must be a JSON object.'
  }
  if (typeof body.text !== 'string') {
    return 'Request body must include a string "text" field.'
  }
  if (!body.text.trim()) {
    return 'Enter text before processing.'
  }
  if (body.text.length > MAX_TEXT_LENGTH) {
    return `Text must be ${MAX_TEXT_LENGTH} characters or fewer.`
  }
  return null
}
