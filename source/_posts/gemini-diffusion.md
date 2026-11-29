---
title: "谷歌Diffusion新玩具实测&技术猜测"
date: 2025-06-08 21:49:31
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/gemini-diffusion/01.jpg
---

<p data-xhs-body="true">因为今年以来Diffusion Model的概念被热炒，从2月份被ICLR25 workshop接受的LlaDa，诺亚和HKU推出的Dream 7B，到今年五月份Google放出的Gemini Diffusion，各种挂着&#34;Diffusion&#34;旗号的模型架构开始被大众所熟知。不论是否是MDM的冷饭热炒，还是真正出现了突破性的架构设计，这些模型的基本能力已经接近大部分非Reasoning模型，同时，d1为代表的直接GRPO LlaDa的技术路线显得突破不太足（虽然也在MATH上涨点，但是难题能力没上去，不知道是数据原因还是算法设计原因）。昨天收到邮件可以测试Gemini Diffusion了，今天就利用内测机会重新做了很多测试，主要focus在math reasoning和graph problem reasoning上，也蹭热点测了一下高考二卷的情况，主要结论：</p>

<p data-xhs-body="true">0&#46; 快！体感不存在COT增长带来的速度瓶颈，16384最大长度下依然能到900tokens&#47;s&#46;</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/gemini-diffusion/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：Gemini Diffusion 实验页面"><img class="nolazyload" src="/blog-raincedar/img/xhs/gemini-diffusion/01.jpg" width="1080" height="518" loading="lazy" decoding="async" alt="Gemini Diffusion 实验页面"></a><figcaption><span class="rc-figure-no">P1</span><span>Gemini Diffusion 实验页面</span><a href="/blog-raincedar/img/xhs/gemini-diffusion/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">1&#46; 第一个有意思的发现是，在高难度图问题（TSP等NP问题，用的Graph Arena&#40;ICLR25&#41;测试，欢迎follow）上，模型表现出了类似Qwen的pass&#64;32能力，但达到max&#95;length时会出现大量repetition现象（P2）。</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/gemini-diffusion/02.jpg" target="_blank" rel="noopener" aria-label="打开原图：图问题的第一次测试"><img class="nolazyload" src="/blog-raincedar/img/xhs/gemini-diffusion/02.jpg" width="1080" height="552" loading="lazy" decoding="async" alt="图问题的第一次测试"></a><figcaption><span class="rc-figure-no">P2</span><span>图问题的第一次测试</span><a href="/blog-raincedar/img/xhs/gemini-diffusion/02.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">2&#46; 基于我们之前做post&#45;training的经验，无长文本输出能力的AR小模型在低温下经常这样，但是LlaDa类似的MDM模型在block&#62;&#61;output&#95;len（block指LlaDa用的semi&#45;autoregressive remasking中的文本分块）的情况下是不会出现复读的，所以合理猜测Gemini Diffusion内部肯定还是有基于block的结构。</p>

<p data-xhs-body="true">3&#46; 正因为这种block结构的限制，模型在单轮多任务分析上明显弱于多轮对话，可能是因为blocks的划分无法很好地处理跨任务的block分配。</p>

<p data-xhs-body="true">4&#46; 高考二卷整体效果是比较惊艳的，除了19&#45;3的马尔可夫压轴证明有问题之外（P3），中档计算类题目都很扎实，感觉能打Gemini 2&#46;5 Flash（官方对标是2&#46;0），但是模型pass&#64;1太不稳定了，需要多几次shot才能出合理的结果</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/gemini-diffusion/03.jpg" target="_blank" rel="noopener" aria-label="打开原图：高考题输出截图"><img class="nolazyload" src="/blog-raincedar/img/xhs/gemini-diffusion/03.jpg" width="1080" height="561" loading="lazy" decoding="async" alt="高考题输出截图"></a><figcaption><span class="rc-figure-no">P3</span><span>高考题输出截图</span><a href="/blog-raincedar/img/xhs/gemini-diffusion/03.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">5&#46; 模型的传统算法知识还是不太够，但是已经远远超越开源模型，也和Google扎实的预训练有关，即使可能同为MDM，Gemini Diffusion的基础对话能力和创造性都很好，也不会出现幻觉。</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/gemini-diffusion/04.jpg" target="_blank" rel="noopener" aria-label="打开原图：在线编程答题截图"><img class="nolazyload" src="/blog-raincedar/img/xhs/gemini-diffusion/04.jpg" width="1080" height="557" loading="lazy" decoding="async" alt="在线编程答题截图"></a><figcaption><span class="rc-figure-no">P4</span><span>在线编程答题截图</span><a href="/blog-raincedar/img/xhs/gemini-diffusion/04.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/gemini-diffusion/05.jpg" target="_blank" rel="noopener" aria-label="打开原图：在线编程的另一轮输出"><img class="nolazyload" src="/blog-raincedar/img/xhs/gemini-diffusion/05.jpg" width="1080" height="555" loading="lazy" decoding="async" alt="在线编程的另一轮输出"></a><figcaption><span class="rc-figure-no">P5</span><span>在线编程的另一轮输出</span><a href="/blog-raincedar/img/xhs/gemini-diffusion/05.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">6&#46; Google自己对这个模型期望还是蛮足的，增添了一些除了QA之外的玩法，他们叫instant edit，目前来看是对文本直接做diffusion修改而不是prefill的范式。（P4&#47;P5）</p>

<p data-xhs-body="true">7&#46; 多语言能力（P6）：一般，中文reasoning能力会大幅下降<br>&#35;大模型&#91;话题&#93;&#35; &#35;Gemini&#91;话题&#93;&#35; &#35;LLM&#91;话题&#93;&#35; &#35;NLP&#91;话题&#93;&#35; &#35;Diffusion&#91;话题&#93;&#35; &#35;科研&#91;话题&#93;&#35; &#35;Google&#91;话题&#93;&#35;</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/gemini-diffusion/06.jpg" target="_blank" rel="noopener" aria-label="打开原图：多语言测试"><img class="nolazyload" src="/blog-raincedar/img/xhs/gemini-diffusion/06.jpg" width="1080" height="527" loading="lazy" decoding="async" alt="多语言测试"></a><figcaption><span class="rc-figure-no">P6</span><span>多语言测试</span><a href="/blog-raincedar/img/xhs/gemini-diffusion/06.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

---

[小红书原帖](https://xhslink.cn/o/68LZllni62U)
