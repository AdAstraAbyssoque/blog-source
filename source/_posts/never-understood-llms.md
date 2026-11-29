---
title: "而我从未真正理解大模型"
date: 2025-12-28 23:59:30
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/never-understood-llms/01.jpg
---

<p data-xhs-body="true" class="rc-lead">写在 2025 的尾巴。</p>

<p data-xhs-body="true">在物理学中，当光源向观测者飞速靠近，频率变高，光谱蓝移。</p>

<p data-xhs-body="true">而在 AI 的 Training Pipeline 里，信息熵正在疯狂向早期移动。曾经 RL 里的问题变成了 RFT 蒸馏的标配，曾经 SFT 下沉到了 CPT 。整个业界都在加速，试图在 Base Model 阶段就穷尽所有的数据分布。</p>

<p data-xhs-body="true">但在我常常感到一种关于流形的焦虑。</p>

<p data-xhs-body="true">DeepSeek&#45;R1 展现的 Grokking 固然迷人，但我们真的教会模型 Reasoning 了吗？还是说，我们只是用 CoT 在训练数据的高维凸包里，做了一次密度极高的插值？</p>

<p data-xhs-body="true">只要问题还在流形附近，模型就是神；一旦需要真正的 OOD ，需要跳跃到未知的流形上，它依然会坠落。</p>

<p data-xhs-body="true">师兄曾说，Attention 是 O&#40;N&#94;2&#41;的全连接图，Linear 是O&#40;N&#41;的状态压缩。但你永远无法在极限压缩历史的同时，保留所有的可能性。</p>

<p data-xhs-body="true">这或许为啥我还在挣扎 Paper，执意要在 27 Fall 寻找一个 PhD。</p>

<p data-xhs-body="true">比起在工业界见证 SOTA 的更迭，我更想知道，如何打破这个流形的边界。</p>

<p data-xhs-body="true">AGI 也许会来，也许不会。但在它到来之前，我希望我们依然保留着对原理最原始的敬畏。</p>

<p data-xhs-body="true">2026，祝我们都能找到自己的流形。</p>

<p data-xhs-body="true" class="rc-original-tags">&#35;大模型&#91;话题&#93;&#35; &#35;年度总结&#91;话题&#93;&#35; &#35;LLM&#91;话题&#93;&#35; &#35;Agent&#91;话题&#93;&#35; &#35;Gemini&#91;话题&#93;&#35; &#35;强化学习&#91;话题&#93;&#35; &#35;科研&#91;话题&#93;&#35; &#35;算法工程师&#91;话题&#93;&#35; &#35;AI&#91;话题&#93;&#35; &#35;我的2025&#91;话题&#93;&#35;</p>

<h2>年末长文原图</h2>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 1 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/01.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 1 页"></a><figcaption><span class="rc-figure-no">P1</span><span>年末长文原图 · 第 1 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<details class="rc-supplement"><summary>继续阅读原图 <span>6 张</span></summary>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/02.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 2 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/02.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 2 页"></a><figcaption><span class="rc-figure-no">P2</span><span>年末长文原图 · 第 2 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/02.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/03.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 3 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/03.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 3 页"></a><figcaption><span class="rc-figure-no">P3</span><span>年末长文原图 · 第 3 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/03.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/04.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 4 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/04.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 4 页"></a><figcaption><span class="rc-figure-no">P4</span><span>年末长文原图 · 第 4 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/04.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/05.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 5 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/05.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 5 页"></a><figcaption><span class="rc-figure-no">P5</span><span>年末长文原图 · 第 5 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/05.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/06.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 6 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/06.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 6 页"></a><figcaption><span class="rc-figure-no">P6</span><span>年末长文原图 · 第 6 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/06.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/07.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 7 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/07.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 7 页"></a><figcaption><span class="rc-figure-no">P7</span><span>年末长文原图 · 第 7 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/07.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</details>

---

[小红书原帖](https://xhslink.cn/o/547kZoP5Rb4)
