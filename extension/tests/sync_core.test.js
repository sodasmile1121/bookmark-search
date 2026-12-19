// Run: cd extension && npm install && npm test   (the extraction tests need jsdom, a dev dependency; they are skipped without it)
const test = require('node:test');
const assert = require('node:assert');
const { createStopTracker, extractPost } = require('../sync_core.js');

test('stops only after N consecutive existing posts', () => {
  const t = createStopTracker(5);
  const stops = ['existing', 'existing', 'existing', 'existing', 'existing'].map((s) => t.push(s));
  assert.deepStrictEqual(stops, [false, false, false, false, true]);
});

test('does not stop at the first duplicate: a re-saved old post jumps to the top and newer posts may follow', () => {
  const t = createStopTracker(5);
  const seq = ['existing', 'new', 'new', 'existing', 'existing', 'new', 'existing'];  // at most 2 consecutive existing posts
  assert.ok(seq.every((s) => t.push(s) === false));
});

test('a new post in between resets the count', () => {
  const t = createStopTracker(3);
  ['existing', 'existing'].forEach((s) => t.push(s));
  assert.strictEqual(t.consecutive, 2);
  t.push('new');
  assert.strictEqual(t.consecutive, 0);
  assert.strictEqual(t.push('existing'), false);
});

test('invalid does not affect the count', () => {
  const t = createStopTracker(2);
  t.push('existing');
  t.push('invalid');
  assert.strictEqual(t.consecutive, 1);
  assert.strictEqual(t.push('existing'), true);
});

test('all-new posts (first full sync) never trigger the stop', () => {
  const t = createStopTracker(5);
  assert.ok(Array.from({ length: 500 }, () => t.push('new')).every((x) => x === false));
});

let JSDOM = null;
try { ({ JSDOM } = require('jsdom')); } catch { /* without jsdom the extraction tests are skipped */ }

const html = (inner) => `<body>${inner}</body>`;
function dom(inner) {
  const d = new JSDOM(html(inner));
  // jsdom does not implement innerText (browsers do); use textContent instead, which still verifies selectors and field assembly
  Object.defineProperty(d.window.HTMLElement.prototype, 'innerText', { get() { return this.textContent; } });
  return d.window.document;
}

test('extractPost: extracts code, author, text and time', { skip: !JSDOM }, () => {
  const doc = dom(`<div data-pressable-container="true">
    <a href="https://www.threads.com/@abc.def/post/Xy9zQ4mWvRt"><time datetime="2026-11-29T12:35:55.000Z">1d</time></a>
    <div lang="zh-TW"><span>三天兩夜</span><span>去高雄</span></div><img><img><video></video></div>`);
  const p = extractPost(doc.querySelector('div[lang]'), '2026-12-10T00:00:00.000Z');
  assert.strictEqual(p.code, 'Xy9zQ4mWvRt');
  assert.strictEqual(p.author, 'abc.def');
  assert.strictEqual(p.text, '三天兩夜去高雄');
  assert.strictEqual(p.lang, 'zh-TW');
  assert.strictEqual(p.time, '2026-11-29T12:35:55.000Z');
  assert.strictEqual(p.imgCount, 2);
  assert.strictEqual(p.hasVideo, true);
});

test('extractPost: lang is not hard-coded (zh-CN must work too)', { skip: !JSDOM }, () => {
  const doc = dom(`<div data-pressable-container><a href="https://www.threads.com/@x/post/AbCdE12345"></a><div lang="zh-CN">简体内容</div></div>`);
  assert.strictEqual(extractPost(doc.querySelector('div[lang]'), 'n').lang, 'zh-CN');
});

test('extractPost: returns null when no post URL is found (e.g. a div[lang] that is not a post)', { skip: !JSDOM }, () => {
  const doc = dom(`<div data-pressable-container><div lang="zh-TW">沒有連結</div></div><div lang="en">不在容器內</div>`);
  const [a, b] = doc.querySelectorAll('div[lang]');
  assert.strictEqual(extractPost(a, 'n'), null);
  assert.strictEqual(extractPost(b, 'n'), null);
});
