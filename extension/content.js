// Adds a sync button to the Threads saved page. Nothing happens until the user clicks it (no background activity).
// Flow: scroll and scrape -> send each batch to the backend -> use the new/existing statuses to detect N consecutive existing posts -> stop -> ask the backend to embed the new posts.
(() => {
  if (window.__collectionSync) return;
  window.__collectionSync = true;

  const { createStopTracker, extractPost, getScroller } = globalThis.SyncCore;
  const CONSECUTIVE_EXISTING_LIMIT = 5;  // stop after this many consecutive existing posts (not at the first duplicate: a re-saved old post jumps to the top, so newer posts may follow)
  const IDLE_LIMIT = 8;                  // stop after this many consecutive rounds that load no new posts (avoids getting stuck at the bottom)
  const WAIT_MS = 2500;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const send = (msg) => chrome.runtime.sendMessage(msg);

  // ---- UI (textContent only, never innerHTML) ----
  const box = document.createElement('div');
  box.style.cssText = 'position:fixed;right:16px;bottom:16px;z-index:2147483647;font:14px system-ui,sans-serif;' +
    'background:#fff;color:#111;border:1px solid #ccc;border-radius:10px;padding:10px 12px;box-shadow:0 2px 10px #0003;max-width:300px';
  const btn = document.createElement('button');
  btn.textContent = 'Sync saved posts';
  btn.style.cssText = 'padding:6px 12px;border:0;border-radius:6px;background:#111;color:#fff;cursor:pointer;font-size:14px';
  const status = document.createElement('div');
  status.style.cssText = 'margin-top:6px;color:#555;white-space:pre-line';
  status.textContent = 'Reload the whole saved page first, then click. Nothing starts until you click.';
  box.append(btn, status);
  document.documentElement.append(box);

  let running = false, cancelled = false;
  const say = (t) => { status.textContent = t; };

  btn.addEventListener('click', async () => {
    if (running) { cancelled = true; say('Stopping…'); return; }
    if (!location.pathname.includes('saved')) { say('Use this on the Saved page (the URL should contain /saved).'); return; }
    running = true; cancelled = false; btn.textContent = 'Stop';
    try { await sync(); } catch (e) { say('Failed: ' + e.message); }
    running = false; btn.textContent = 'Sync saved posts';
  });

  async function sync() {
    const seen = new Set();
    const tracker = createStopTracker(CONSECUTIVE_EXISTING_LIMIT);
    const totals = { new: 0, existing: 0, invalid: 0 };
    let idle = 0, reason = '';

    while (!cancelled) {
      const els = [...document.querySelectorAll('div[lang]')];
      const batch = [];                       // in on-screen order (newest to oldest); this order is what the "consecutive existing" check relies on
      for (const el of els) {
        const item = extractPost(el, new Date().toISOString());
        if (!item || seen.has(item.url)) continue;
        seen.add(item.url); batch.push(item);
      }
      if (batch.length) {
        const res = await send({ type: 'import', items: batch });
        if (!res || !res.ok) throw new Error((res && res.error) || 'Import failed');
        for (const s of res.statuses) {
          totals[s] += 1;
          if (!reason && tracker.push(s)) reason = `${CONSECUTIVE_EXISTING_LIMIT} posts in a row already exist`;
        }
        if (reason) break;
      }
      idle = batch.length ? 0 : idle + 1;
      say(`Seen ${seen.size} | new ${totals.new} | existing ${totals.existing} | consecutive existing ${tracker.consecutive}/${CONSECUTIVE_EXISTING_LIMIT}`);
      if (idle >= IDLE_LIMIT) { reason = 'Reached the bottom (several rounds with nothing new)'; break; }

      const last = els[els.length - 1];
      if (last) last.scrollIntoView({ block: 'end' });
      const sc = getScroller(last, document);
      if (sc) {
        if (idle >= 2) { sc.scrollTop -= 600; await sleep(500); }  // when stuck, scroll up a little and back down to re-trigger loading
        sc.scrollTop = sc.scrollHeight;
      }
      await sleep(WAIT_MS);
    }

    say(`${cancelled ? 'Stopped manually' : 'Stop reason: ' + reason}\nNew ${totals.new} | existing ${totals.existing} | invalid ${totals.invalid}\nBuilding the vector index…`);
    if (totals.new > 0) {
      const idx = await send({ type: 'index' });
      if (!idx || !idx.ok) throw new Error('Posts were imported, but building embeddings failed: ' + ((idx && idx.error) || ''));
      say(`Done. ${totals.new} new posts, ${idx.indexed} embedded, ready to search.`);
    } else {
      say(`Done. No new posts (${totals.existing} already existed).`);
    }
  }
})();
