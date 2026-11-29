---
title: "Seed Prover观察日记|好工作回头看"
date: 2025-09-09 01:19:25
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/seed-prover/01.jpg
---

<p data-xhs-body="true" class="rc-lead">今晚受了点刺激&#91;微笑R&#93;小红书翻关注居然又刷到Seed Prover了，明明是七月IMO时期的工作回头看还是太超前了，尤其是从agent工程视角来看。</p>

<p data-xhs-body="true">记得八月初去ICML在广州的math for ai workshop，有机会听Seed Prover作者演讲后觉得整套框架真的是很成熟的工程，表现在以下几点：</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/seed-prover/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：原帖封面：Seed Prover 观察日记"><img class="nolazyload" src="/blog-raincedar/img/xhs/seed-prover/01.jpg" width="1080" height="1440" loading="lazy" decoding="async" alt="原帖封面：Seed Prover 观察日记"></a><figcaption><span class="rc-figure-no">P1</span><span>原帖封面：Seed Prover 观察日记</span><a href="/blog-raincedar/img/xhs/seed-prover/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">1&#46; Seed Prover的heavy mode在生成数千条引理（lemmas）后，这些引理之间存在复杂的逻辑依赖关系。是否存在构建了一个动态的（类）知识图谱来管理这些引理？如果是，这个图谱的结构是怎样的？在推理过程中，模型是如何利用这种图谱结构来进行更深层次的逻辑链条检索，而不仅仅是基于语义相似度的检索？<br>&#91;感觉和DAG有关系，另外，从单COT的工作上说，之前也有很多做DAG推理链条建模的工作&#93;</p>

<p data-xhs-body="true">2&#46; 时序。当一个Seed&#45;Prover的工作节点证明了一个新引理，这个状态更新是立即广播并对所有其他节点可见，还是会in batch的同步？各有优劣，如何权衡。</p>

<p data-xhs-body="true">3&#46; LLM的上下文窗口是有限的，但引理池是巨大的。Delta Prover在迭代修复时，会将失败的证明和错误信息喂回模型。但更进一步，当Seed&#45;Prover的Proposer生成了数千个猜想后，其中大量猜想会被证明是错误的或无法证明的。这些“此路不通”的负面知识是否被有效利用了？</p>

<p data-xhs-body="true">4&#46; 在证明的初期阶段，模型可能需要更宏观、更具方向性的引理。而在证明的收尾阶段，可能需要非常具体、细节化的引理来填补最后的逻辑漏洞。系统能否根据当前证明的阶段，动态地调整检索策略？</p>

<p data-xhs-body="true">5&#46; 发散性问题。论文中不止一次的提到了难度排序。我们如何对这些定理做难度排序是一个很好的命题。形式化证明系统可以简单采用rule base&#47;甚至类似AST的方法，那自然语言呢？</p>

<p data-xhs-body="true">感觉呈现在面前是一个很大的DAG。原来最终回归到了熟悉的NP图问题吗（笑）&#91;暗中观察R&#93;</p>

<p data-xhs-body="true">Seed&#45;Prover实质上是很强大的工程bfs，Delta Prover证明了内蕴的能力能通过精巧的Agentic框架dfs激发。</p>

<p data-xhs-body="true">Seed怎么这么强啊&#91;抓狂R&#93;&#91;抓狂R&#93;羡慕Seed的第365天&#91;哭惹R&#93;<br>&#35;大模型&#91;话题&#93;&#35; &#35;智能体&#91;话题&#93;&#35; &#35;Seed&#91;话题&#93;&#35; &#35;NLP&#91;话题&#93;&#35; &#35;Reasoning&#91;话题&#93;&#35; &#35;LLM&#91;话题&#93;&#35;  &#35;科研&#91;话题&#93;&#35; &#35;算法&#91;话题&#93;&#35;</p>

---

[小红书原帖](https://xhslink.cn/o/2LIN88eq7ZZ)
