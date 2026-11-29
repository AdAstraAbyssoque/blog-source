'use strict';
const { createHash } = require('node:crypto');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

hexo.extend.filter.register('after_render:html', function(data) {
  // Only the real blog homepage has this masthead. Preserve the other theme routes.
  const marker = '<div id="random-banner">';
  if (!data.includes(marker)) return data;
  const root = hexo.config.root || '/';
  const v = createHash('sha256').update(readFileSync(join(hexo.base_dir, 'source/js/raincedar-scene.js')))
    .digest('hex').slice(0, 10);
  const masthead = `<section class="rc-landing" aria-labelledby="rc-landing-title">
<div class="rc-landing-copy">
<p class="rc-landing-kicker">个人手记</p>
<h1 id="rc-landing-title">落羽杉</h1>
<p class="rc-landing-subtitle">写技术，也写日常。</p>
<nav class="rc-landing-nav" aria-label="博客入口"><a href="#recent-posts">读近作 <span aria-hidden="true">↓</span></a><a href="${root}archives/">归档</a></nav>
</div>
<div class="rc-landing-stage" aria-hidden="true"><svg class="rc-landing-art" viewBox="0 0 440 320" aria-hidden="true" focusable="false">
<g class="rc-scene-sun"><circle cx="318" cy="106" r="52"/><circle cx="318" cy="106" r="66"/></g>
<g class="rc-scene-limbs">
<path class="rc-scene-trunk" d="M55 302C131 286 176 253 207 216S264 135 298 57"/>
<path d="M90 292c28-28 36-48 52-74m-18 60c44-12 72-22 108-47m-93 36c21-26 31-51 43-88m-21 70c68-9 97-25 127-48m-113 33c15-21 24-44 31-78m-13 58c40-5 72-17 107-44m-87 26c12-24 17-44 21-73m-5 50c32-6 65-19 91-44m-71 17c7-22 11-44 12-63m6 32c26-10 46-25 58-39m-48 15 5-32"/>
<path class="rc-scene-needles" d="m138 223-8 6m6 0 12-8m-16 15-13 7m13-5 14-8m33-43-9 9m8-6 10-9m-13 19-14 9m14-5 16-13m42-60-8 10m8-3 7-10m-12 23-11 9m11-6 14-15m22-41-7 10m7-4 7-12m49 45-10 4m-3 6-14 5m62-53-15 9m6 1-14 4m-14 57-15 6m-43 22-14 4m-33-73-13 10m26-25 7-8m74-68 2-10"/>
</g>
</svg></div>
<div class="rc-landing-rule" aria-hidden="true"></div>
</section>`;
  return data.replace(marker,'<div id="random-banner" class="rc-home-banner">'+masthead)
    .replace('</body>',`<script defer src="${root}js/raincedar-scene.js?v=${v}"></script></body>`);
}, 990);
