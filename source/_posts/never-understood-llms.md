---
title: "而我从未真正理解大模型"
date: 2025-12-28 23:59:30
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/never-understood-llms/01.jpg
---

## 写在2025尾声：训练蓝移，与无法触及的流形

站在 2025 的尾巴上，回看这一年。

### 训练蓝移

这个词是我自己编的〔原图表情〕

> 在物理学中，蓝移代表光源向观测者靠近，频率变高，能量变大。

**一个可见的训练趋势是：RL 的部分正在靠近 SFT (RFT)，以往 SFT 的部分被用作 CPT/Mid-Train，而以往 CPT 的窗口长度则成为了 Pre-Train 的标配。**

整个训练管线的信息和能量密度都在向早期移动。

预训练方面，一个值得注意的点是，MiMo-v2 用了 32k 的预训练长度训练模型，这也得益于 Sparse Attention 的广泛应用。

后训练方面的例子，参考 AgentFrontier，不再赘述。

数据的趋势大家可以留成作业，自己品一下。

> So, Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?

Matters，我们造新的 Base Model（或者半新不新），轮子飞起来就行〔原图表情〕

### 泛化和帕累托前沿

今年我们有幸见到了模型从高联一等奖到 IMO 金牌的华丽转变。我们也在 DeepSeek-R1 中见到了 Grokking 的魅力。但很遗憾，在目前的学习范式下 (CoT)，人类无法达到通用意义上的泛化。

模型是学习数据的天才。在训练集高密度覆盖的任务上，表现完美。

但是，只要问题的复杂度超过了窗口长度能承载的线性铺展极限，或者问题需要极强的 OOD 抽象能力，CoT 就会失效。

一个可能的讲法是，**它只能在训练数据覆盖的流形附近做插值，无法真正跳跃到未知的流形上。** 好消息是，至少这类任务没有被训练收敛到一个不完美的策略上。

值得注意的是，我们并不能训练出一个不使用外在 Router 就能同时在 IOI 和通用任务上保持 Token 用量合理且答案最佳的模型（除了 Gemini 3）。而我不认为我们已经权衡好了显式 CoT 增长与其可能带来的通用性影响。

帕累托前沿本质上没有被外推，但是它插值带来的影响已经很大了〔原图表情〕

### Arch Research（有点烧脑子）

至少我们需要一个全新的架构。

敬爱的师兄有一个极好的观点：如果我们把 Full Attention 建模成一个全连接稠密图 (O(N^2))，那么 Sparse Attention 就是对图拓扑结构的直接优化——剪枝，无论是用新的 Router 去搞事还是其他方式（参考 DeepSeek Sparse Attn），本质都是为了逼近 O(N log N)。

而 DeltaNet (Linear Attn) 则是对图的降维与状态压缩。试图把整个图的交互历史无损压缩进一个固定大小的状态 S 中，直接将复杂度暴力压到 O(N)。

按照我的理解，Delta Rule 的本质是在写入新边前，先做正交投影减去冲突的旧边，配合 Gating 动态遗忘，让静态图可以变为动态的、流式的图。

令人遗憾的是，长上下文捕捉和多跳能力依然依赖于 Hybrid 架构当中的 Full Attn。（这也跟工业界忘记测长上下文的 Benchmark 有关系，图结构推理 Bench 测一下就能看效果。）所以我们不得不一直疯狂过拟合。

你不能在压缩历史的同时，保留所有的可能性。

**Transformer 被建模成 DAG（有向无环图），但人类的思维真的是 DAG 吗**〔原图表情〕

> hhh，可以品一下。

### 应用，以及小模型

不可否认的是，大家都在往 LLM 投钱，感觉更多是出于对 LLM 的恐惧而非真正的大规模盈利场景。

但另外一件值得注意的事是，**针对追赶者的大模型的后训练成本在不断减少。** On Policy Distillation (我还是喜欢 GKD 这个说法)，以及黑盒蒸馏 (MSRA)，使得蒸馏前沿模型的成本前所未有地降低，甚至 Meta 也开始拿 Qwen 开刀了。

另外没能预料到豆包手机这个风口也是被我撞上了，LLM 的一个有前景的应用域确实是端侧。

值得注意的端侧在大模型公司中没有技术壁垒（AutoGLM 一发，甚至有说智谱不负责任的）但是端侧风险与日俱增。抛开黑灰产不谈，云端上传用户操作数据在不少用户看来还是很危险的事情。感觉现在的范式不如 Google 的 FunctionGemma，270M 的模型，纯本地，安全。当然，如果用户不追求信息完全保密的话，肯定是云端模型更好用。

**AI在情感和游戏终于在蔡胖的小模型发布后看到了一丝曙光，** 值得期待的是，26年内必然有一款NPC有LLM control的游戏，能够适应角色设定并花里胡哨地〔原图表情〕和用户互动。

### 展望

**最大的展望是哪天出门被车撞了，然后天降一位好导收留我做 27/28PhD。不想过早留在工业界做业务的工作，想搞点好玩的有意思的**〔原图表情〕

关于 LLM，希望它别太快了，现在小红书已经 Gemini/GPT 文泛滥了，等哪天 Arxiv 也泛滥了，顶会审稿真的会崩塌的。

关于 AGI。在新的范式下，在有限的数据下（Cite Google），预训练范式的革新能带来更好的数据利用效率，我们会有更好的模型的，至于什么是AGI，那就交给后人评定。

**2025 呼啸而过，所有的蓝移和红移最终都将成为历史的背景辐射。明年见。**

<details class="rc-supplement rc-xhs-caption">
<summary>小红书配文（导读）</summary>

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

</details>

<details class="rc-supplement rc-original-scans">
<summary>小红书原图 <span>7 张</span></summary>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 1 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/01.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 1 页"></a><figcaption><span class="rc-figure-no">P1</span><span>年末长文原图 · 第 1 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/02.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 2 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/02.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 2 页"></a><figcaption><span class="rc-figure-no">P2</span><span>年末长文原图 · 第 2 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/02.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/03.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 3 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/03.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 3 页"></a><figcaption><span class="rc-figure-no">P3</span><span>年末长文原图 · 第 3 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/03.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/04.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 4 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/04.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 4 页"></a><figcaption><span class="rc-figure-no">P4</span><span>年末长文原图 · 第 4 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/04.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/05.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 5 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/05.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 5 页"></a><figcaption><span class="rc-figure-no">P5</span><span>年末长文原图 · 第 5 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/05.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/06.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 6 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/06.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 6 页"></a><figcaption><span class="rc-figure-no">P6</span><span>年末长文原图 · 第 6 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/06.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/never-understood-llms/07.jpg" target="_blank" rel="noopener" aria-label="打开原图：年末长文原图 · 第 7 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/never-understood-llms/07.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="年末长文原图 · 第 7 页"></a><figcaption><span class="rc-figure-no">P7</span><span>年末长文原图 · 第 7 页</span><a href="/blog-raincedar/img/xhs/never-understood-llms/07.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

</details>

---

[小红书原帖](https://xhslink.cn/o/547kZoP5Rb4)
