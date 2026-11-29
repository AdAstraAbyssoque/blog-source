'use strict';

// The default theme links to demonstration payment accounts. Do not render
// these blocks, even when the theme merge reinstates its default QR array.
function withoutDemoSupport(html) {
 const remove = /<div\b[^>]*\bclass="(?:console-card-group-reward|rewardLeftButton|share-link mobile)"[^>]*>/gi;
 let m;
 while ((m=remove.exec(html))) {
  const div=/<div\b[^>]*>|<\/div\s*>/gi;
  div.lastIndex=m.index+m[0].length;
  let depth=1, edge;
  while((edge=div.exec(html))) {
   depth+=edge[0][1]==='/'?-1:1;
   if(depth===0)break;
  }
  if(depth!==0)throw new Error('Unclosed demo-support template block');
  html=html.slice(0,m.index)+html.slice(div.lastIndex);
  remove.lastIndex=m.index;
 }
 return html;
}
if(typeof hexo!=='undefined')hexo.extend.filter.register('after_render:html',withoutDemoSupport,1007);
if(typeof module!=='undefined')module.exports=withoutDemoSupport;
