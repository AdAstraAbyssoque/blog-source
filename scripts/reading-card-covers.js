'use strict';
// Only switch the generated preview image in article cards, not the article's
// header, original figure gallery, social metadata, or source images.
const covers = {
  'benchmark-notes/01.webp': 'benchmark-notes.svg',
  'chatgpt-native-tools/01.jpg': 'chatgpt-native-tools.svg',
  'doubao-phone/01.jpg': 'doubao-phone.svg',
  'never-understood-llms/01.jpg': 'never-understood-llms.svg',
  'seed-prover/01.jpg': 'seed-prover.svg',
  'gemini-25-reasoning/01.jpg': 'gemini-25-reasoning.svg',
  'kimi-k2/01.jpg': 'kimi-k2.svg',
};
function readingCardCovers(html, root = '/blog-raincedar/') {
  return html.replace(/<img\b[^>]*>/gi, tag => {
    if (!/\bclass="[^"]*\bpost_bg\b[^"]*"/i.test(tag)) return tag;
    return tag.replace(/(\s(?:src|data-lazy-src)=")([^"]+)"/gi, (all, prefix, url) => {
      const key = url.match(/\/img\/xhs\/([^"?#]+)$/)?.[1];
      return key && Object.prototype.hasOwnProperty.call(covers, key) ? prefix+root+'img/covers/reframed/'+covers[key]+'"' : all;
    });
  });
}
if (typeof hexo !== 'undefined') hexo.extend.filter.register('after_render:html', (html) => readingCardCovers(html, hexo.config.root), 1005);
if (typeof module !== 'undefined') module.exports = readingCardCovers;
