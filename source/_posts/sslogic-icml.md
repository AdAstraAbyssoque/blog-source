---
title: "大三一作 ICML+1！Agentic 逻辑数据合成"
date: 2026-05-01 03:09:00
categories: 人工智能
tags:
  - 小红书技术笔记
top_group_index: 56
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/02.webp
---

<p class="rc-lead">是第一篇一作！（已经荒了好一会了）</p>

在腾讯混元 HY 做的一篇工作，感谢已然四散的各位作者们也感谢没有撤稿重投COLM的自己…（代码和论文已开源arxiv!）

有开心也有超级郁闷的点…

超级感谢认真审稿的2分和3分老师，指出了paper实现需要补充的很多细节，也成功在rebuttal 期间利用仅有的一批资源跑完了补充实验…也打动了2分的老师提分到4分并狠狠站我🥺

也感谢AC愿意捞起这篇boardline(4443) 的paper…感谢老师对new idea的认可

但另一篇4分的三作 paper反而没有收到好消息…从没有看到inperson确认就开始纠结…感觉很逆天和心疼[完啦R]

整体来说本篇paper提出了一种完整的基于A gent的数据合成方案，用于合成高质量高难度的LLM纯推理数据集，可增强私有数据集效果，也可基于现有数据集进行迭代和增强（感谢Seed Enigmata），并提升模型的reasoning能力（泛化，包括数学与推理，大概5pp+吧），做了很多消融证明Full Agent Automatic的有效性。（当然这个东东按现在的搞法得用Agent SDK重写一遍，加上一些优化的trick）

论文内容见图…

<div class="rc-figure-series">
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/sslogic-icml/02.webp" target="_blank" rel="noopener" aria-label="打开原图：从人工编写到 Agent 元合成的三种路径"><img class="nolazyload" src="/blog-raincedar/img/xhs/sslogic-icml/02.webp" width="1862" height="650" loading="lazy" decoding="async" alt="从人工编写到 Agent 元合成的三种路径"></a><figcaption><span class="rc-figure-no">P2</span><span>从人工编写到 Agent 元合成的三种路径</span><a href="/blog-raincedar/img/xhs/sslogic-icml/02.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/sslogic-icml/03.webp" target="_blank" rel="noopener" aria-label="打开原图：任务族元合成流程"><img class="nolazyload" src="/blog-raincedar/img/xhs/sslogic-icml/03.webp" width="1794" height="1080" loading="lazy" decoding="async" alt="任务族元合成流程"></a><figcaption><span class="rc-figure-no">P3</span><span>任务族元合成流程</span><a href="/blog-raincedar/img/xhs/sslogic-icml/03.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/sslogic-icml/04.webp" target="_blank" rel="noopener" aria-label="打开原图：逻辑与数学推理结果"><img class="nolazyload" src="/blog-raincedar/img/xhs/sslogic-icml/04.webp" width="1425" height="1080" loading="lazy" decoding="async" alt="逻辑与数学推理结果"></a><figcaption><span class="rc-figure-no">P4</span><span>逻辑与数学推理结果</span><a href="/blog-raincedar/img/xhs/sslogic-icml/04.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</div>

蛮有意思的是，我们仅用逻辑数据集此前很少学术界 Paper复现的 了R1的 Grokking现象…(P5)

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/sslogic-icml/05.webp" target="_blank" rel="noopener" aria-label="打开原图：训练中反思类 token 的变化"><img class="nolazyload" src="/blog-raincedar/img/xhs/sslogic-icml/05.webp" width="940" height="526" loading="lazy" decoding="async" alt="训练中反思类 token 的变化"></a><figcaption><span class="rc-figure-no">P5</span><span>训练中反思类 token 的变化</span><a href="/blog-raincedar/img/xhs/sslogic-icml/05.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

当然确实做的还不太完美，比如随着自己对基模认识的加深，发现框架的稳定性和局限性(其实有更好的第一性原理)不够，以及Opus己出，很多节点可以换更好的实现[完啦R]本人依然怀念那个没有AgentSDK手搓Agent的时代，用了(前) AI lab 方老师的框架…

超级感动地哭了😭孩子苦了太久了，感谢那一点点运气对曾经努力的馈赠

欢迎老师们批评指正[完啦R]也小小期望一下Hy3.x能更好，孩子能去一趟首尔就更好了…

<p class="rc-original-tags">#大模型 #Agent #ICML #LLM #Reasoning #混元 #腾讯 #青云计划</p>

<details class="rc-supplement"><summary>补充原图 <span>3 张</span></summary>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/sslogic-icml/06.webp" target="_blank" rel="noopener" aria-label="打开原图：等 token 预算下的训练对比"><img class="nolazyload" src="/blog-raincedar/img/xhs/sslogic-icml/06.webp" width="908" height="602" loading="lazy" decoding="async" alt="等 token 预算下的训练对比"></a><figcaption><span class="rc-figure-no">P6</span><span>等 token 预算下的训练对比</span><a href="/blog-raincedar/img/xhs/sslogic-icml/06.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/sslogic-icml/07.webp" target="_blank" rel="noopener" aria-label="打开原图：生成任务的复杂度与模式覆盖"><img class="nolazyload" src="/blog-raincedar/img/xhs/sslogic-icml/07.webp" width="956" height="578" loading="lazy" decoding="async" alt="生成任务的复杂度与模式覆盖"></a><figcaption><span class="rc-figure-no">P7</span><span>生成任务的复杂度与模式覆盖</span><a href="/blog-raincedar/img/xhs/sslogic-icml/07.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/sslogic-icml/08.webp" target="_blank" rel="noopener" aria-label="打开原图：任务生成流程的诊断"><img class="nolazyload" src="/blog-raincedar/img/xhs/sslogic-icml/08.webp" width="912" height="1186" loading="lazy" decoding="async" alt="任务生成流程的诊断"></a><figcaption><span class="rc-figure-no">P8</span><span>任务生成流程的诊断</span><a href="/blog-raincedar/img/xhs/sslogic-icml/08.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</details>

---

[小红书原帖](https://www.xiaohongshu.com/explore/69f3a8f8000000003502d615)

> P1 为审稿后台截图，保留在小红书原帖。
