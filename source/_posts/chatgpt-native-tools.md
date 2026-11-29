---
title: "简要阐述ChatGPT的原生Tools"
date: 2026-02-24 00:58:18
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/chatgpt-native-tools/01.jpg
---

<p data-xhs-body="true" class="rc-lead">春节收假啦！祝大家开工大吉，开学快乐，ACL好分，ICML接暖心审稿人，COLM idea全都work&#91;烟花R&#93;</p>

<p data-xhs-body="true">其实很早之前就已经写好了初稿，但是直到现在才排的版，排版系统永远是我的痛&#91;扯脸H&#93;</p>

<p data-xhs-body="true">我第一次玩ChatGPT是在22年的12月，那时候还很难注册账号，找了一个第三方的Mock站点，用他们转发的接口玩了玩，那个时候ChatGPT真的是胡言乱语的小孩。如果说那个时候的faithfulness大概是30&#37; 的样子，那现在的ChatGPT在接入各种web工具之后，其实已经到达75&#37; 的样子，当然也得看不同的领域的训练数据多少。</p>

<p data-xhs-body="true">我一月底开始玩OpenClaw，Mac mini崩了一次又一次，老是它自己把自己搞崩，越深入越发现，不同的模型展现出的自我意识和自驱力其实是不一样的，这一点，Claude做的真的很好。所以大家玩OC或者其他的领域，总是喜欢用Claude，而不是ChatGPT。</p>

<p data-xhs-body="true">但我依旧相信ChatGPT的创新能力和产品能力。虽然很多时候，oai老是做出一些令用户疑惑的动作。来自于它的工作里面，其实包含了很多至今仍未开源的，和至今仍未被别人发现的一些insight，ChatGPT有，Anthropic有，但我很难确认其他。</p>

<p data-xhs-body="true">说回国内，豆包应该是国内模型公司里面支持工具最全的一家，整体感觉豆包的RAG水平和search水平已经是全球前列了，这点元宝就没有很好嵌合微信的公众号搜索之类的，需要批评&#91;扯脸H&#93;之前让豆包做了一道GAIA的题，本来以为它会老老实实在Google Scholar里面搜好，把PDF下载下来，读PDF找到各种数据，然后做数据分析。但我是真的没想到seed佬们直接把各种各样的arxiv PDF库全都干进RAG里面了，豆包能收回的返回，其实异常精准&#91;皱眉R&#93;</p>

<p data-xhs-body="true">不过元宝有一个好处，就是公众号永远有一些非常有意思且独特的context，这些context不会在其他任何地方出现，比如各种攻略。对于字节和阿里来说，可能自己拿到的多模态信息更多，而非纯文本信息。（说起来还挺佩服Gemini全模态的，虽然至今不知道Gemini全模态是单一模型还是Agent Sys）</p>

<p data-xhs-body="true">总之，对ChatGPT产品的一种好奇心造就了这篇analysis，中间肯定有一些错误和错漏，因为我做事情很多都是黑盒做的，希望大家谅解，更希望从中找到一些有意思的地方和insight，也可以多多讨论和合作，向各位大佬学习了&#91;皱眉R&#93;</p>

<p data-xhs-body="true" class="rc-original-tags">&#35;大模型&#91;话题&#93;&#35;  &#35;PhD&#91;话题&#93;&#35; &#35;Agent&#91;话题&#93;&#35;  &#35;LLM&#91;话题&#93;&#35;  &#35;ai&#91;话题&#93;&#35;  &#35;research&#91;话题&#93;&#35; &#35;写论文的精神状态&#91;话题&#93;&#35;</p>

<h2>长文原图</h2>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 1 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/01.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 1 页"></a><figcaption><span class="rc-figure-no">P1</span><span>长文原图 · 第 1 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<details class="rc-supplement"><summary>继续阅读原图 <span>14 张</span></summary>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/02.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 2 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/02.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 2 页"></a><figcaption><span class="rc-figure-no">P2</span><span>长文原图 · 第 2 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/02.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/03.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 3 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/03.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 3 页"></a><figcaption><span class="rc-figure-no">P3</span><span>长文原图 · 第 3 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/03.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/04.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 4 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/04.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 4 页"></a><figcaption><span class="rc-figure-no">P4</span><span>长文原图 · 第 4 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/04.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/05.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 5 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/05.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 5 页"></a><figcaption><span class="rc-figure-no">P5</span><span>长文原图 · 第 5 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/05.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/06.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 6 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/06.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 6 页"></a><figcaption><span class="rc-figure-no">P6</span><span>长文原图 · 第 6 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/06.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/07.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 7 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/07.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 7 页"></a><figcaption><span class="rc-figure-no">P7</span><span>长文原图 · 第 7 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/07.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/08.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 8 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/08.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 8 页"></a><figcaption><span class="rc-figure-no">P8</span><span>长文原图 · 第 8 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/08.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/09.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 9 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/09.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 9 页"></a><figcaption><span class="rc-figure-no">P9</span><span>长文原图 · 第 9 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/09.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/10.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 10 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/10.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 10 页"></a><figcaption><span class="rc-figure-no">P10</span><span>长文原图 · 第 10 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/10.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/11.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 11 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/11.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 11 页"></a><figcaption><span class="rc-figure-no">P11</span><span>长文原图 · 第 11 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/11.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/12.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 12 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/12.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 12 页"></a><figcaption><span class="rc-figure-no">P12</span><span>长文原图 · 第 12 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/12.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/13.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 13 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/13.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 13 页"></a><figcaption><span class="rc-figure-no">P13</span><span>长文原图 · 第 13 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/13.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/14.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 14 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/14.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 14 页"></a><figcaption><span class="rc-figure-no">P14</span><span>长文原图 · 第 14 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/14.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/15.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 15 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/15.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 15 页"></a><figcaption><span class="rc-figure-no">P15</span><span>长文原图 · 第 15 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/15.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</details>

---

[小红书原帖](https://xhslink.cn/o/2oK3HnOLU0j)
