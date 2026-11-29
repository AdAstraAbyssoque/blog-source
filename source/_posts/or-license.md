---
title: "分享一下共一发的运筹 Agent bench🥳"
date: 2026-10-20 23:43:00
categories: 人工智能
tags:
  - 小红书技术笔记
top_group_index: 59
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/or-license/01.webp
---

<p class="rc-lead">很高兴能有机会共一和HKU和HKUST的团队发布OR-License并成为今天的 daily papers 之一！</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/01.webp" target="_blank" rel="noopener" aria-label="打开原图：OR-License 项目主页"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/01.webp" width="1631" height="1080" loading="lazy" decoding="async" alt="OR-License 项目主页"></a><figcaption><span class="rc-figure-no">P1</span><span>OR-License 项目主页</span><a href="/blog-raincedar/img/xhs/or-license/01.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

我们希望使用真实产业界的数据和意图，对LLM Agent进行Eval。以相对难的难度，尝试触及确认现在的Frontier Model是否可以被放入一个原生的，面对运筹服务甲方的环境中，给出媲美人类专家的方案[抽泣R]OR-License基于真实商业项目构建的End2End构建运筹学 Benchmark，利用这类超长程任务，测试Agent的真多轮运筹能力。

OR-License的原始数据来自 3.68M USD的运筹优化商单

为了尽量还原真实场景，我们优化了user stimulator，尽可能保证多轮稳定性（甚至甲方的原始性格特征）[嘻嘻R]

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/10.webp" target="_blank" rel="noopener" aria-label="打开原图：用户模拟与评测流程"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/10.webp" width="1080" height="1440" loading="lazy" decoding="async" alt="用户模拟与评测流程"></a><figcaption><span class="rc-figure-no">P10</span><span>用户模拟与评测流程</span><a href="/blog-raincedar/img/xhs/or-license/10.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

我们发现，现有的Frontier LLM，并没有能完全击败人类专家，但也有部分LLM(例如OAI/Qwen)交出了超过人类优化的结果当然除了得分，我们也做了大量的Trajs Analysis，得到了一些有意思的结论，这里分享给大家：

<div class="rc-figure-series">
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/05.webp" target="_blank" rel="noopener" aria-label="打开原图：模型与人类专家的结果分布"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/05.webp" width="1618" height="1080" loading="lazy" decoding="async" alt="模型与人类专家的结果分布"></a><figcaption><span class="rc-figure-no">P5</span><span>模型与人类专家的结果分布</span><a href="/blog-raincedar/img/xhs/or-license/05.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/06.webp" target="_blank" rel="noopener" aria-label="打开原图：多轮运筹中的能力拆分"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/06.webp" width="1351" height="1080" loading="lazy" decoding="async" alt="多轮运筹中的能力拆分"></a><figcaption><span class="rc-figure-no">P6</span><span>多轮运筹中的能力拆分</span><a href="/blog-raincedar/img/xhs/or-license/06.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</div>

1. LLM不太会拆解问题，与在大规模商业问题上做规划。人类专家更频繁地通过子问题划分、状态传递和有效界来组织搜索。

2. 我们发现，人类专家更倾向自己设计一个容易迭代的目标，利用通用求解器进行敏捷迭代，而非使用大规模计算的原始目标，但LLM很少学到这一点（26.4%）。

3. 我们做了Failure Analysis，发现大部分模型对甲方的意图把握并不全面，并不能在多轮当中时刻对齐甲方的所有需求。

4. 在排除题目引导的可能性的情况下，一部分模型显示出相当的应试思维，而非解决商业问题的能力。大家都喜欢梭哈写代码，但反而是后续的debug和reflection，以及自我检查，提升了准确率。

5. 自我迭代是相当重要的。类似2中的观点，我们认为需要做好一个超长程的任务，需要a. 明确的目标建模 b. 短而快的迭代策略 c. 对意图的合理理解

<div class="rc-figure-series">
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/08.webp" target="_blank" rel="noopener" aria-label="打开原图：方案生成以及修正行为"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/08.webp" width="1364" height="1080" loading="lazy" decoding="async" alt="方案生成以及修正行为"></a><figcaption><span class="rc-figure-no">P8</span><span>方案生成以及修正行为</span><a href="/blog-raincedar/img/xhs/or-license/08.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/09.webp" target="_blank" rel="noopener" aria-label="打开原图：不同模型的行为差异"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/09.webp" width="1230" height="1080" loading="lazy" decoding="async" alt="不同模型的行为差异"></a><figcaption><span class="rc-figure-no">P9</span><span>不同模型的行为差异</span><a href="/blog-raincedar/img/xhs/or-license/09.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</div>

大致这样啦，很喜欢mlsbench的网页，照着大佬们的website搓了一版，是很喜欢的风格，大家可以体验一下！or-license dot com 即可！也快速上传到了hf，harbor dataset的上传在推进当中

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/11.webp" target="_blank" rel="noopener" aria-label="打开原图：项目页面的任务示例"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/11.webp" width="1080" height="1440" loading="lazy" decoding="async" alt="项目页面的任务示例"></a><figcaption><span class="rc-figure-no">P11</span><span>项目页面的任务示例</span><a href="/blog-raincedar/img/xhs/or-license/11.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p class="rc-original-tags">#Agent #科研 #大模型 #运筹学 #LLM #HKU #Opus #GPT #万物猜想 #我在小红书做研究</p>

<details class="rc-supplement"><summary>补充原图 <span>4 张</span></summary>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/02.webp" target="_blank" rel="noopener" aria-label="打开原图：论文首页"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/02.webp" width="1206" height="499" loading="lazy" decoding="async" alt="论文首页"></a><figcaption><span class="rc-figure-no">P2</span><span>论文首页</span><a href="/blog-raincedar/img/xhs/or-license/02.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/03.webp" target="_blank" rel="noopener" aria-label="打开原图：各模型的运筹结果"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/03.webp" width="2213" height="1080" loading="lazy" decoding="async" alt="各模型的运筹结果"></a><figcaption><span class="rc-figure-no">P3</span><span>各模型的运筹结果</span><a href="/blog-raincedar/img/xhs/or-license/03.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/04.webp" target="_blank" rel="noopener" aria-label="打开原图：原帖发布时的 Daily Papers 页面"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/04.webp" width="1280" height="856" loading="lazy" decoding="async" alt="原帖发布时的 Daily Papers 页面"></a><figcaption><span class="rc-figure-no">P4</span><span>原帖发布时的 Daily Papers 页面</span><a href="/blog-raincedar/img/xhs/or-license/04.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/or-license/07.webp" target="_blank" rel="noopener" aria-label="打开原图：不同规划方式的表现"><img class="nolazyload" src="/blog-raincedar/img/xhs/or-license/07.webp" width="1274" height="1080" loading="lazy" decoding="async" alt="不同规划方式的表现"></a><figcaption><span class="rc-figure-no">P7</span><span>不同规划方式的表现</span><a href="/blog-raincedar/img/xhs/or-license/07.webp" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</details>

---

[小红书原帖](https://www.xiaohongshu.com/explore/6ad78c1c000000002802506a)
