---
title: "读后感 | CodeBoost：代码片段增强"
date: 2025-08-10 16:59:48
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/codeboost/01.jpg
---

<p data-xhs-body="true">读到Code RL领域为数不多的论文了&#91;捂脸R&#93;Data centric的code模型工作，Code I&#47;O的idea的伸展版本。<br>1&#46; 最大团策划 &#40;Maximum&#45;Clique Curation&#41;&#58; 从海量代码中筛选出具有代表性且多样化的训练语料库 。<br>2&#46; 双向预测 &#40;Bi&#45;directional Prediction&#41;&#58; 模型通过正向（预测代码执行输出）和反向（完成代码填空）两种任务进行学习。<br>3&#46; 错误感知预测 &#40;Error&#45;Aware Prediction&#41;&#58; 从正确和错误的执行结果中同时提取学习信号，让模型能够预测和理解代码错误。<br>4&#46; 异构增强 &#40;Heterogeneous Augmentation&#41;&#58; 通过对代码的数字和逻辑进行变动，丰富训练数据的多样性，从而增强代码语义。<br>5&#46; 异构奖励 &#40;Heterogeneous Rewarding&#41;&#58; 结合格式正确性、标准输出（stdout）正确性和标准错误（stderr）正确性，为模型优化提供更全面的监督信号。<br>&#45;&#45;&#45;<br>存在一些值得讨论的点：<br>1&#46; 作者的预处理数据方法为MCP，而不是做图算法大家直觉上更应做的MIS，而且MIS作为补图等价，计算方法应该更精确，甚至即使是NP也能利用稀疏结构加速。不然感觉很绕，而且这里的近似策略也没用到AST，很不鲁棒。<br>2&#46; 整体idea还是不太干燥，感觉最后结论和Code I&#47;O类似，代码片段正向执行确实更牛逼。<br>3&#46; 作者的ablation选择了total score来体现，关键是多个benchmark最好不要直接加在一起，应该用z&#45;score或者其他正则手段，否则我觉得这样对于各个组件讨论的ablation是可疑的。<br>&#45;&#45;&#45;<br>还是向作者Salute&#91;吧唧R&#93;毕竟最近没看到多少code RL的工作了，感觉比数学RL难做多了，之前大家都说基建难做，工程量还是挺大的&#91;赞R&#93;<br>&#35;LLM&#91;话题&#93;&#35; &#35;大模型&#91;话题&#93;&#35; &#35;科研&#91;话题&#93;&#35; &#35;数据科学&#91;话题&#93;&#35; &#35;代码&#91;话题&#93;&#35; &#35;RL&#91;话题&#93;&#35; &#35;RL&#91;话题&#93;&#35;</p>

<details class="rc-supplement rc-image-notes">
<summary>图中补充笔记（P2、P3）</summary>

研究人员指出，现有的代码大语言模型通常依赖于“人工指令-最终答案”对进行后训练，但高质量编程指令的收集既耗费人力又难以规模化。与此同时，原始的代码片段却随处可见，资源丰富。这种数据可用性的不平衡限制了基于指令的后训练方法的发展。

为解决这一瓶颈，该研究提出了CodeBoost框架，其核心思想是仅通过原始代码片段，而非人工指令，来增强代码大语言模型的能力。该框架包含五大关键组成部分：

- **最大团策划 (Maximum-Clique Curation):** 从海量代码中筛选出具有代表性且多样化的训练语料库。
- **双向预测 (Bi-directional Prediction):** 模型通过正向（预测代码执行输出）和反向（完成代码填空）两种任务进行学习。
- **错误感知预测 (Error-Aware Prediction):** 从正确和错误的执行结果中同时提取学习信号，让模型能够预测和理解代码错误。
- **异构增强 (Heterogeneous Augmentation):** 通过对代码的数字和逻辑进行变动，丰富训练数据的多样性，从而增强代码语义。
- **异构奖励 (Heterogeneous Rewarding):** 结合格式正确性、标准输出（stdout）正确性和标准错误（stderr）正确性，为模型优化提供更全面的监督信号。

### 效果与性能

研究团队通过在多个主流代码大语言模型和公开基准测试集上的大量实验，验证了CodeBoost框架的有效性。

实验结果表明，集成了CodeBoost后，所有测试模型的综合性能得分均获得了提升。具体来看：

- **Qwen2.5-Coder-7B-Instruct** 的总分从327.0提升至334.6。
- **Llama-3.1-8B-Instruct** 的总分获得了近16分的显著增长，从242.0提升至258.1。
- **Seed-Coder-8B-Instruct** 在本身强大的基线上，总分从356.2进一步提升至359.6，成为所有测试模型中表现最佳的模型。
- **Yi-Coder-9B-Chat** 的总分也获得了5分的增长，证明了CodeBoost在不同模型架构和尺寸上的可扩展性和普适性 14141414。

此外，该研究还对不同模型尺寸（1.5B, 3B, 7B）的Qwen2.5-Coder模型进行了测试，结果显示CodeBoost对所有尺寸的模型性能都有稳定的提升，进一步证明了其良好的可扩展性。

</details>

<h2>论文与读后感原图</h2>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：论文首页及主要结果"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/01.jpg" width="1080" height="627" loading="lazy" decoding="async" alt="论文首页及主要结果"></a><figcaption><span class="rc-figure-no">P1</span><span>论文首页及主要结果</span><a href="/blog-raincedar/img/xhs/codeboost/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<details class="rc-supplement"><summary>继续阅读原图 <span>8 张</span></summary>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/02.jpg" target="_blank" rel="noopener" aria-label="打开原图：方法摘记"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/02.jpg" width="1018" height="547" loading="lazy" decoding="async" alt="方法摘记"></a><figcaption><span class="rc-figure-no">P2</span><span>方法摘记</span><a href="/blog-raincedar/img/xhs/codeboost/02.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/03.jpg" target="_blank" rel="noopener" aria-label="打开原图：效果与局限摘记"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/03.jpg" width="967" height="477" loading="lazy" decoding="async" alt="效果与局限摘记"></a><figcaption><span class="rc-figure-no">P3</span><span>效果与局限摘记</span><a href="/blog-raincedar/img/xhs/codeboost/03.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/04.jpg" target="_blank" rel="noopener" aria-label="打开原图：代码片段之间的距离"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/04.jpg" width="608" height="501" loading="lazy" decoding="async" alt="代码片段之间的距离"></a><figcaption><span class="rc-figure-no">P4</span><span>代码片段之间的距离</span><a href="/blog-raincedar/img/xhs/codeboost/04.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/05.jpg" target="_blank" rel="noopener" aria-label="打开原图：任务形式与最大团构造"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/05.jpg" width="589" height="831" loading="lazy" decoding="async" alt="任务形式与最大团构造"></a><figcaption><span class="rc-figure-no">P5</span><span>任务形式与最大团构造</span><a href="/blog-raincedar/img/xhs/codeboost/05.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/06.jpg" target="_blank" rel="noopener" aria-label="打开原图：正向任务奖励"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/06.jpg" width="612" height="418" loading="lazy" decoding="async" alt="正向任务奖励"></a><figcaption><span class="rc-figure-no">P6</span><span>正向任务奖励</span><a href="/blog-raincedar/img/xhs/codeboost/06.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/07.jpg" target="_blank" rel="noopener" aria-label="打开原图：正向任务流程"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/07.jpg" width="607" height="415" loading="lazy" decoding="async" alt="正向任务流程"></a><figcaption><span class="rc-figure-no">P7</span><span>正向任务流程</span><a href="/blog-raincedar/img/xhs/codeboost/07.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/08.jpg" target="_blank" rel="noopener" aria-label="打开原图：逆向任务流程"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/08.jpg" width="1080" height="454" loading="lazy" decoding="async" alt="逆向任务流程"></a><figcaption><span class="rc-figure-no">P8</span><span>逆向任务流程</span><a href="/blog-raincedar/img/xhs/codeboost/08.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/codeboost/09.jpg" target="_blank" rel="noopener" aria-label="打开原图：消融实验"><img class="nolazyload" src="/blog-raincedar/img/xhs/codeboost/09.jpg" width="624" height="415" loading="lazy" decoding="async" alt="消融实验"></a><figcaption><span class="rc-figure-no">P9</span><span>消融实验</span><a href="/blog-raincedar/img/xhs/codeboost/09.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</details>

---

[小红书原帖](https://xhslink.cn/o/43lfS2xmXPC)
