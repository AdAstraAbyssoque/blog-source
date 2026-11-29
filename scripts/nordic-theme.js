'use strict';

// Retain every route and AnZhiYu's stylesheet. Keep our presentation
// overrides separate so theme updates and later post imports remain safe.
hexo.extend.filter.register('after_generate', async function () {
  const compiledPath = 'css/index.css';
  const original = this.route.get(compiledPath);
  if (!original) return;
  const parts = [];
  for await (const bytes of original) parts.push(Buffer.from(bytes));
  this.route.set('css/anzhiyu-base.css', Buffer.concat(parts));
  this.route.set(compiledPath, '@import url("./anzhiyu-base.css");\n@import url("./raincedar-nordic.css");\n');
}, 1000);
