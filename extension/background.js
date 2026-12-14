// Service worker: calls the local backend on behalf of the page.
// Requests from the page (threads.com) to 127.0.0.1 are likely blocked by its CSP / CORS; an extension with host_permissions is not restricted.
// The secret lives only in chrome.storage.local and never appears in the threads.com page context.
const DEFAULTS = { baseUrl: 'http://127.0.0.1:8000', token: '' };

async function callBackend(path, body) {
  const { baseUrl, token } = await chrome.storage.local.get(DEFAULTS);
  if (!token) return { ok: false, error: 'IMPORT_TOKEN is not set (see the extension options page)' };
  let res;
  try {
    res = await fetch(baseUrl + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Import-Token': token },
      body: JSON.stringify(body || {}),
    });
  } catch (e) {
    return { ok: false, error: `Cannot reach the backend (${baseUrl}). Is the server running?` };
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) return { ok: false, error: data.detail || `HTTP ${res.status}` };
  return { ok: true, ...data };
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  // Only accept messages from our own content script (a tab on threads.com)
  if (sender.id !== chrome.runtime.id || !sender.tab || !String(sender.tab.url).startsWith('https://www.threads.com/')) {
    sendResponse({ ok: false, error: 'unauthorized sender' });
    return false;
  }
  if (msg.type === 'import') callBackend('/api/import', { items: msg.items }).then(sendResponse);
  else if (msg.type === 'index') callBackend('/api/index').then(sendResponse);
  else { sendResponse({ ok: false, error: 'unknown message' }); return false; }
  return true; // asynchronous response
});
