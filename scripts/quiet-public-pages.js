'use strict';

// The public reading views do not need analytics, external scripts, or
// third-party resources. Old static URLs keep working, and normal links,
// original figures, and details disclosures do not need theme JavaScript.
function quietPublicPages(data) {
  const canonical = data.match(/<link rel="canonical" href="([^"]+)"/);
  if (!canonical) return data;
  const {pathname, origin} = new URL(canonical[1]);
  const root = '/blog-raincedar/';
  if (origin !== 'https://adastraabyssoque.github.io' || !pathname.startsWith(root)) return data;
  const route = pathname.slice(root.length);
  // The theme's badge is a configured city, not an IP lookup.
  data = (function(data){return data.replace(/(<span class="post-meta-position") title="作者IP属地为(?:长沙|广州)"(><i class="anzhiyufont anzhiyu-icon-location-dot"><\/i>)(?:长沙|广州)(<\/span>)/g,'$1 title="所在地"$2广州$3');})(data);
  if (!/^(?:$|archives(?:\/|$)|categories\/人工智能(?:\/|$)|tags\/小红书技术笔记(?:\/|$)|page\/)/.test(decodeURI(route)) &&
      !data.includes('data-xhs-body="true"')) return data;
  const local = (value) => /^(?:\/blog-raincedar\/|data:|#)/i.test(value) ||
    value.startsWith(origin + root);
  const keepScene = /<script defer src="\/blog-raincedar\/js\/raincedar-scene\.js\?v=[a-f0-9]+"><\/script>/i.exec(data);
  data = data.replace(/<script\b[^>]*>[\s\S]*?<\/script\s*>/gi, '')
    .replace(/<(iframe|object|embed)\b[^>]*>(?:[\s\S]*?<\/\1\s*>)?/gi, '')
    .replace(/<link\b[^>]*>/gi, (tag) => {
      const href = tag.match(/\bhref="([^"]+)"/i)?.[1];
      if (/\brel="canonical"/i.test(tag)) return tag;
      return href && local(href) ? tag : '';
    })
    .replace(/<(?:img|source)\b[^>]*>/gi, (tag) => {
      const candidate = tag.match(/\bdata-lazy-src="([^"]+)"/i)?.[1];
      if (candidate && local(candidate)) tag = tag.replace(/\ssrc="[^"]*"/i,' src="' + candidate + '"');
      const src = tag.match(/\ssrc="([^"]+)"/i)?.[1];
      if (src && !local(src)) return '';
      return tag.replace(/\s(?:data-lazy-src|srcset|data-srcset)="[^"]*"/gi, '');
    })
    .replace(/\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*')/gi, '');
  const policy = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'none'; frame-src 'none'; object-src 'none'; form-action 'self'; base-uri 'self'";
  const chrome = '<style>body{opacity:1!important}#page-header #nav,#rightside,#sidebar,#loading-box,#console,#post-comment,#music-control{display:none!important}#rc-safe-nav{display:flex;align-items:center;justify-content:space-between;padding:12px max(20px,calc((100% - 1320px)/2));gap:14px;background:var(--rc-surface);border-bottom:1px solid var(--rc-line);font-size:14px;position:relative;z-index:2}#rc-safe-nav a{color:var(--rc-moss);white-space:nowrap}#rc-safe-nav a:first-child{font:400 22px/1.3 var(--rc-editorial);margin-right:auto}#page-header.not-top-img{height:14px!important}#home_top{margin-top:0!important}#post-top-cover img:not([src]){display:none}</style>';
  const nav = '<nav id="rc-safe-nav" aria-label="博客导航"><a href="' + root + '">落羽杉</a><a href="' + root + 'tags/小红书技术笔记/">小红书笔记</a><a href="' + root + 'archives/">归档</a></nav>';
  data = data.replace(/<head>/i, '<head><meta http-equiv="Content-Security-Policy" content="' + policy + '">')
    .replace('</head>',chrome+'</head>')
    .replace(/<body[^>]*>/i,(tag)=>tag+nav);
  if (keepScene) data = data.replace('</body>',keepScene[0]+'</body>');
  return data;
}
if (typeof hexo !== 'undefined') hexo.extend.filter.register('after_render:html', quietPublicPages, 1010);
if (typeof module !== 'undefined') module.exports = quietPublicPages;
