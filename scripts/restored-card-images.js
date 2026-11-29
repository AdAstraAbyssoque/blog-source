'use strict';
// Serve the original older card artwork from the public blog itself.
// This is scoped to feed cards, not article images or the legacy Markdown.
const artwork = {
 'O46DH1.jpg':'blue-study.webp',
 'O46H8I.jpg':'hello-world.webp',
 'O46Qf6.jpg':'mingru.webp',
 'ODBXwI.webp':'ubuntu-frequency.webp',
 'ODP3xD.png':'taixu.webp',
 'ODPu8I.png':'seaside.webp',
 'ODtPsC.jpg':'catching-shadows.webp',
 'ODwPf1.jpg':'arxiv-trends.webp',
};
hexo.extend.filter.register('after_render:html', function (data) {
 const root = hexo.config.root || '/';
 return data.replace(/<img\b[^>]*>/gi, tag => {
  if (!/\bclass="[^"]*\bpost_bg\b[^"]*"/i.test(tag)) return tag;
  const m = tag.match(/\s(?:data-lazy-src|src)\s*=\s*"(?:https?:)?\/\/ooo\.0x0\.ooo\/\d{4}\/\d{2}\/\d{2}\/([\w.]+)"/i);
  if (!m || !Object.prototype.hasOwnProperty.call(artwork,m[1])) return tag;
  const url = root + 'img/covers/restored/' + artwork[m[1]];
  return tag.replace(/\sdata-lazy-src\s*=\s*"[^"]*"/i,'')
    .replace(/\ssrc\s*=\s*"[^"]*"/i,' src="' + url + '" decoding="async"');
 });
}, 1003);
