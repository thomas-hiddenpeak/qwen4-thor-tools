// Minimal transport peer for offline CI. The explicit SDK test runs replace
// this package with a locally installed OpenAI SDK using the same fixtures.
const assert = require('node:assert/strict');

exports.OpenAI = class {
  constructor({ baseURL, fetch, maxRetries }) {
    assert.equal(maxRetries, 0);
    this.get = async (path, options) => {
      assert.equal(options.maxRetries, 0);
      return (await fetch(baseURL + path, { method: 'GET' })).json();
    };
    this.chat = { completions: { create: async (body, options) => {
      assert.equal(options.maxRetries, 0);
      const response = await fetch(baseURL + '/chat/completions',
        { method: 'POST', body: JSON.stringify(body) });
      if (!response.ok) {
        const { error } = await response.json();
        throw Object.assign(new Error(error.message), { code: error.code, status: response.status });
      }
      if (!body.stream) return response.json();
      const lines = (await response.text()).split('\n');
      return lines.filter(line => line.startsWith('data: {')).map(line => JSON.parse(line.slice(6)));
    } } };
  }
};
