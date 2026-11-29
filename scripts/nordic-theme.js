'use strict';
const { createHash } = require('node:crypto');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const version = (base, file) => createHash('sha256')
  .update(readFileSync(join(base, 'source', file))).digest('hex').slice(0, 10);

// Link the current overrides explicitly; phones can otherwise cache the old
// import chain even when Pages is already serving new HTML.
hexo.extend.filter.register('after_render:html', function (data) {
  const v = version(hexo.base_dir, 'css/raincedar-nordic.css');
  const root = hexo.config.root || "/";
  const preload = `<link rel="preload" href="${root}fonts/raincedar-song-core-dd7038638b.woff2" as="font" type="font/woff2" crossorigin>`;
  return data.replace(/(href=["'][^"']*?css\/index\.css)(["'])/i, '$1?v=' + v + '$2').replace('</head>', preload + '</head>');
}, 980);


// Retain every route and AnZhiYu's stylesheet. Keep our presentation
// overrides separate so theme updates and later post imports remain safe.
hexo.extend.filter.register('after_generate', async function () {
  const compiledPath = 'css/index.css';
  const original = this.route.get(compiledPath);
  if (!original) return;
  const parts = [];
  for await (const bytes of original) parts.push(Buffer.from(bytes));
  this.route.set('css/anzhiyu-base.css', Buffer.concat(parts));
  const v = version(hexo.base_dir, 'css/raincedar-nordic.css');
  this.route.set(compiledPath, '@import url("./anzhiyu-base.css");\n@import url("./raincedar-nordic.css?v=' + v + '");\n');
}, 1000);
