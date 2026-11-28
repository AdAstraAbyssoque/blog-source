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

  // The theme emits some recommendation links directly from the post path.
  data = data.replace(/(<a\b[^>]*?\bhref\s*=\s*)(["'])(\/?\d{4}\/\d{2}\/\d{2}\/[^"'<>]+)\2/gi,
    (_, before, quote, target) => before + quote + root + target.replace(/^\//, '') + quote);

  // Keep the original recommendation tiles, but show them without a click.
  // The theme already uses the same tiles directly on narrow screens.
  if (data.includes('class="topGroup"') && data.includes('id="todayCard"')) {
    data = data.replace('</head>', '<style id="raincedar-visible-home-cards">.topGroup > .recent-post-item{display:flex}.topGroup > #todayCard{display:none}</style></head>');
  }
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
