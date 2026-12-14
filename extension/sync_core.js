// Pure sync logic (no network, no page globals); loadable in both the browser and Node so it can be tested.
(function (root) {
  // Stop condition: stop only after `limit` consecutive "existing" posts.
  // Do not stop at the first duplicate: a re-saved old post jumps to the top, and newer posts may follow.
  function createStopTracker(limit) {
    let consecutive = 0;
    return {
      push(status) {            // feed statuses in saved-page order (newest to oldest); returns true when it is time to stop
        if (status === 'existing') consecutive += 1;
        else if (status === 'new') consecutive = 0;
        return consecutive >= limit;   // 'invalid' does not affect the count
      },
      get consecutive() { return consecutive; },
    };
  }

  // Extract one post from a div[lang] (the post body element). Class names are obfuscated, so selectors use div[lang] and [data-pressable-container].
  function extractPost(el, nowIso) {
    const box = el.closest('[data-pressable-container]');
    const url = box && box.querySelector('a[href*="/post/"]') && box.querySelector('a[href*="/post/"]').href;
    if (!url) return null;
    const m = url.match(/@([^/]+)\/post\/([^/?#]+)/);
    if (!m) return null;
    const timeEl = box.querySelector('time');
    return {
      url,
      code: m[2],
      author: m[1],
      lang: el.lang,
      text: el.innerText,
      time: (timeEl && timeEl.getAttribute('datetime')) || null,
      imgCount: box.querySelectorAll('img').length,
      hasVideo: !!box.querySelector('video'),
      boxText: box.innerText,
      scrapedAt: nowIso,
    };
  }

  // Find the real scroll container around the last post (Threads does not scroll the window).
  function getScroller(el, doc) {
    for (let p = el && el.parentElement; p; p = p.parentElement) {
      const oy = getComputedStyle(p).overflowY;
      if ((oy === 'auto' || oy === 'scroll') && p.scrollHeight > p.clientHeight) return p;
    }
    return doc.scrollingElement;
  }

  const api = { createStopTracker, extractPost, getScroller };
  root.SyncCore = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
