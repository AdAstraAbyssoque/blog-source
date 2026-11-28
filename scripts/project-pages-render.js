'use strict';

// Some upstream catalog links bypass url_for; keep them on the Pages project.
hexo.extend.filter.register('after_render:html', function (data) {
  const root = hexo.config.root || '/';
  if (root === '/') return data;
  const rootPath = root.replace(/\/$/, '');
  data = data.replace(/(<a\b[^>]*?\bhref\s*=\s*)(["'])(\/(?!\/)(?:[^"'<>]*))\2/gi,
    (whole, before, quote, target) => {
      if (target === '/' || /^\/(?:archives|categories|tags|page|music|custom-page)(?:\/|$)/.test(target)) {
        return before + quote + rootPath + target + quote;
      }
      return whole;
    });
  return data.replace(/<img\b[^>]*>/gi, (tag) => {
    const m = tag.match(/\sdata-lazy-src\s*=\s*(["'])([^"']+)\1/i);
    if (!m) return tag;
    const candidate = m[2].replace(/^https?:\/\/[^/]+/, '');
    if (!candidate.startsWith(rootPath + '/img/xhs/') &&
        candidate !== rootPath + '/img/accelerate-bench-cover.svg') return tag;
    return tag.replace(m[0], '').replace(/\ssrc\s*=\s*(["'])[^"']*\1/i, ' src="' + candidate + '"')
      .replace(/>$/, ' decoding="async">');
  });
}, 1000);
