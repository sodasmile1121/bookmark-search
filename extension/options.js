const DEFAULTS = { baseUrl: 'http://127.0.0.1:8000', token: '' };
const $ = (id) => document.getElementById(id);
chrome.storage.local.get(DEFAULTS).then(({ baseUrl, token }) => { $('baseUrl').value = baseUrl; $('token').value = token; });
$('save').addEventListener('click', async () => {
  await chrome.storage.local.set({ token: $('token').value.trim() });
  $('msg').textContent = 'Saved';
});
