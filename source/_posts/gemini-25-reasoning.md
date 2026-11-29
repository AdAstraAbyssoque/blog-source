---
title: "Gemini 2.5 观察记录 |  Reasoning篇"
date: 2025-06-19 01:23:20
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/gemini-25-reasoning/01.jpg
---

<p data-xhs-body="true" class="rc-lead">来写晚安小故事啦！</p>

<p data-xhs-body="true">速览了一下Gemini 2&#46;5 技术报告，全文看了，这篇回顾主要关注Reasoning和Post&#45;training部分，最近有空会另外更新一篇agent方向的观察和性能极限的观察（毕竟Humanity&#39;s Last Exam SOTA，还是关闭tool的情况下21，加了tool能刷多少不敢想）</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/gemini-25-reasoning/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：原帖封面：Gemini 2.5 技术报告回顾"><img class="nolazyload" src="/blog-raincedar/img/xhs/gemini-25-reasoning/01.jpg" width="1080" height="1440" loading="lazy" decoding="async" alt="原帖封面：Gemini 2.5 技术报告回顾"></a><figcaption><span class="rc-figure-no">P1</span><span>原帖封面：Gemini 2.5 技术报告回顾</span><a href="/blog-raincedar/img/xhs/gemini-25-reasoning/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">信息量很离散，整体遮遮掩掩（但还是感谢DeepMind老是给我idea），叙述上有一条RL的草蛇灰线。主要观察如下：</p>

<p data-xhs-body="true">1&#46;  RL：报告里提到基于 RLVL 和 RLAIF（这里用Gemini来检测，真是财大气粗） 来提升能力，和 DeepSeek 的 GRM 思路很像，都是为了实现更高效、更细粒度的对齐。 Gemini 2&#46;5 另一个核心贡献在于，它将高级推理和工具调用在 RL 训练环中原生集成（类似search&#45;R1）。不再是简单的“先思考再调用工具”，而是让模型在 RL 过程中学会何时以及如何交错地进行内部思考与外部工具调用（回顾智谱Z1），报告对multi&#45;hop&#47;长文本多跳很有提升（他们还认为长文本多跳能力提升和训练数据质量提升有关）。用了自研的优化 RL 算法（估计是多轮对话和训练效率），这部分细节完全没放。</p>

<p data-xhs-body="true">2&#46;  蒸馏依然是好方法。Gemini 2&#46;5 Pro 是唯一完全体，而 Flash 和 Flash Lite 都是它的蒸馏版本，Gemini 2&#46;5 Flash 的能力不仅远超上一代 Flash，甚至超越了Gemini 1&#46;5 Pro。这个手段继承Gemini 2&#46;0，与之相似Qwen3也follow这条路线，只训练32B和235B，其他都是蒸馏，说明高质量父模型配合先进的蒸馏技术，在SFT阶段能产生巨大的性能飞跃，是提升模型家族性价比和覆盖度的核心手段。不过这样有些坏处，例如没有经过RL把体系重构，针对预训练文本的重复（准确匹配&#47;simhash）会比2&#46;5Pro高很多（基于事实猜测）</p>

<p data-xhs-body="true">3&#46;  推理上的一个活是 Deep Think 并行推理的范式。这套机制允许模型在思考时，创造性地并行生成多个假设或推理路径，然后批判性思维，在内部进行评估、筛选和修正，最后再输出答案（自称）。这个思路和前天荣登量子位的 Multiverse 几乎一致，都是从单路径的 CoT 转向了多路径的探索和批判，另外这可能是很多做优化和infrastructure的同学开始的第一性想法。</p>

<p data-xhs-body="true">4&#46;  思考过程的可控性。报告里提到了原生budget control，模型可以在思考前自行预判并决定think process的长度（之前有人做过）。同时，在AI Studio的API 层面也开放了人为设置 budget，Qwen3的report也有实现。</p>

<p data-xhs-body="true" class="rc-original-tags">&#35;大模型&#91;话题&#93;&#35; &#35;NLP&#91;话题&#93;&#35; &#35;Reasoning&#91;话题&#93;&#35; &#35;后训练&#91;话题&#93;&#35; &#35;Gemini&#91;话题&#93;&#35; &#35;LLM&#91;话题&#93;&#35; &#35;科研&#91;话题&#93;&#35; &#35;算法&#91;话题&#93;&#35;</p>

---

[小红书原帖](https://xhslink.cn/o/J8DoHtZp5i)
