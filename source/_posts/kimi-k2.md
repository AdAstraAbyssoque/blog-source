---
title: "Kimi K2观察日记｜诚意满满"
date: 2025-07-23 00:35:48
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/kimi-k2/01.jpg
---

<p data-xhs-body="true" class="rc-lead">依旧是睡前故事&#91;晚安R&#93;</p>

<p data-xhs-body="true">Kimi一如既往地诚意，公开了包括数据集在内的众多技术细节，也分享了在Muon&#45;clip上的实践。从Agent能力上看，K2无疑是第一个有力挑战Claude顶尖地位的模型。</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/kimi-k2/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：原帖封面：Kimi K2 技术报告解读"><img class="nolazyload" src="/blog-raincedar/img/xhs/kimi-k2/01.jpg" width="1080" height="1440" loading="lazy" decoding="async" alt="原帖封面：Kimi K2 技术报告解读"></a><figcaption><span class="rc-figure-no">P1</span><span>原帖封面：Kimi K2 技术报告解读</span><a href="/blog-raincedar/img/xhs/kimi-k2/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">从RL和SFT的角度出发，找一些有意思的点讨论：</p>

<p data-xhs-body="true">1&#46; 一个有趣的观察是，K2使用的开源数据是OpenCoder和KodCode这类不算太难的数据集，却在LCB上取得了亮眼的成绩。诚然竞赛级Algorithm和Code是两个赛道，其表现是在Agent上的泛化能力，是1T参数带来的Scaling？亦或是来自pt的优质样本？</p>

<p data-xhs-body="true">2&#46; K2的核心是Agentic Intelligence。Tool Spec → Agent &#38; Task → Trajectory，杰出的风口嗅探，因为大部分人需要的不是竞赛级LLM，而是辅助Agent。3000&#43;的MCP训练数据导致了极强的泛化，是多样性数据集泛化的胜利。</p>

<p data-xhs-body="true">3&#46; 难度分配参考POLARIS 4B，两个好处在于，模型overthinking的控制以及对训练效果的稳定把控。不只是从pass&#64;64走向pass&#64;1，更有easy2hard的意味。</p>

<p data-xhs-body="true">4&#46; Faithfulness的实现：一个很有意思的细节是训练了一个“句子级忠实性评判模型”。这个小模型专用于自动化验证每一个推断的合理性（猜测是一个DPO过的0&#46;5B级模型，足够快），为提升模型忠实度（单跳推理）提供了可扩展的方案。</p>

<p data-xhs-body="true">5&#46; 报告提到的开源数据集为：Numinamath，AIMO，以及上面的Code数据。一部分RL数据是类似AutoIF范式的self&#45;play，甚至还有ConerCase生成模型，用于增强指令遵循。STEM数据是闭源的，学术界在STEM上的数据工作还相当原始。</p>

<p data-xhs-body="true">6&#46; K2采用一套混合奖励框架：对客观数据采用rule&#45;base验证，对易被hack的数据则引入LLMasajudge，并在此之上利用actor&#45;critic架构的优势，设计能在线提升critic能力的Self&#45;Critique Rubric Reward机制。</p>

<p data-xhs-body="true">7&#46; Scaling Safety RL：印象里学术界没挂过，想法相当简单，就是多轮RL，攻击模型&#43;GRM打分，构建攻击模型&#45;目标模型&#45;评判模型的循环 ，红队测试自动化，而且可scaling。</p>

<p data-xhs-body="true">8&#46; 有用的工程经验：Long2Short：因为训的是non&#45;Reasoning，做法是直接截断，简洁有效。PTX Loss：混合一部分高质量QA数据，防止RL阶段过拟合，找帕累托最优。Temperature Decay：早期高温探索，后期低温利用。End2End：Muon预训练的ckpt用Muon进行微调时表现最佳。</p>

<p data-xhs-body="true">总而言之，向Kimi团队的无私分享致敬，也向所有为AGI默默耕耘的研究者们致敬。</p>

<p data-xhs-body="true" class="rc-original-tags">&#35;大模型&#91;话题&#93;&#35;  &#35;NLP&#91;话题&#93;&#35; &#35;Reasoning&#91;话题&#93;&#35; &#35;LLM&#91;话题&#93;&#35; &#35;K2&#91;话题&#93;&#35; &#35;Kimi&#91;话题&#93;&#35; &#35;Kimi&#91;话题&#93;&#35; &#35;科研&#91;话题&#93;&#35; &#35;后训练&#91;话题&#93;&#35;</p>

---

[小红书原帖](https://xhslink.cn/o/AHdKq7rQRxp)
