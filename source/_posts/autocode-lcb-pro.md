---
title: "Saining Xie | AutoCode｜LCB Pro新作"
date: 2025-10-17 20:59:45
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/autocode-lcb-pro/02.jpg
---

<p data-xhs-body="true" class="rc-lead">已经成为技术报告博主的形状了，又来发不定期的晚安小故事，这次很新，昨天新发就看了的很好的工作&#91;晚安R&#93;</p>

<p data-xhs-body="true">谢赛宁挂名LCB Pro团队又发技术报告（不得不说是一堆ICPC wf就是强啊）竞赛级数据集样例构造SOTA，应该是第一次用TS手段consist提升数据质量</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/02.jpg" target="_blank" rel="noopener" aria-label="打开原图：竞赛级样例构造流程"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/02.jpg" width="1080" height="650" loading="lazy" decoding="async" alt="竞赛级样例构造流程"></a><figcaption><span class="rc-figure-no">P2</span><span>竞赛级样例构造流程</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/02.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">简单来讲就这样：<br>1&#46; V–G–C&#40;&#43;I&#41;：先写一堆可选项，再用Preliminary Reasoned Data筛出最稳的Validator&#47;Checker；Generator关注小规模穷举&#47;随机&#43;极端&#47;TLE诱发；特殊交互题用新的Interactor<br>2&#46; 在7538题基准上一致性91&#46;1&#37;、FPR3&#46;7&#37;、FNR14&#46;1&#37;；在720题的新基准上一致性98&#46;7&#37;</p>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/03.jpg" target="_blank" rel="noopener" aria-label="打开原图：原帖的结果摘录"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/03.jpg" width="1080" height="389" loading="lazy" decoding="async" alt="原帖的结果摘录"></a><figcaption><span class="rc-figure-no">P3</span><span>原帖的结果摘录</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/03.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/04.jpg" target="_blank" rel="noopener" aria-label="打开原图：样例质量与通过率"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/04.jpg" width="1080" height="589" loading="lazy" decoding="async" alt="样例质量与通过率"></a><figcaption><span class="rc-figure-no">P4</span><span>样例质量与通过率</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/04.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<p data-xhs-body="true">下面开始碎碎念&#91;扯脸H&#93;<br>1&#46; Validator–Generator–Checker框架本身已很常见（快手&#47;字节codecontest&#43;早就发过）。</p>

<p data-xhs-body="true">2&#46; 从Tech Report推测的实现：<br>2a&#46; 输入题目→对LLM发起10组请求，利用reasoning构造preliminary sample，含1条正确&#43;3条接近正确的错误，形成样例集S&#95;r。<br>2b&#46; TS阶段：用V–G–C全部跑过S&#95;r，选Pass最多最鲁棒的一套。<br>2c&#46; Generate&#46;<br>整体缺点就是没有self&#45;evolving，不过没差。</p>

<p data-xhs-body="true">3&#46; 文章给的Takeaways和杂谈：<br>3a&#46; LLMs can generate solvable problems that they themselves are unable to solve&#46;<br>是的：类似于做judge很简单，给solution很难。<br>3b&#46; LLMs tend to create new problems by combining existing problem frameworks and emphasizing knowledge and implementations&#46;<br>同意。可能是范式导致的：有“母题”&#47;单一seed时，更易走成结构重组&#43;细节强化。<br>3c&#46; Novel problems tend to have larger difficulty gains over seed problems&#44; and the generated problems have the highest quality when the corresponding seed problem is moderately difficult&#46;<br>种子太简单，绝对难度仍偏低，质量上限低；种子太难，可操作的有效改动面变窄，只得到边缘增益；中等难度最好。<br>3d&#46; Human experts and LLMs show almost no correlation in their judgment of problem quality and novelty&#46;<br>感觉CHI看到可以水一车&#40;P3&#41;&#91;扯脸H&#93;<br>3e&#46; Difficulty of the generated problem and difficulty gain over the seed problem serve as a better indicator of problem quality than LLM self&#45;evaluations&#46;</p>

<p data-xhs-body="true">做梦都想做的工作&#91;捂脸R&#93;Follow一下<br>&#35;大模型&#91;话题&#93;&#35;  &#35;ICPC&#91;话题&#93;&#35; &#35;Reasoning&#91;话题&#93;&#35;  &#35;Agent&#91;话题&#93;&#35;  &#35;AutoCode&#91;话题&#93;&#35;  &#35;科研笔记&#91;话题&#93;&#35;  &#35;LLM&#91;话题&#93;&#35; &#35;谢赛宁&#91;话题&#93;&#35;</p>

<details class="rc-supplement"><summary>补充原图 <span>6 张</span></summary>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：原帖封面"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/01.jpg" width="1080" height="1440" loading="lazy" decoding="async" alt="原帖封面"></a><figcaption><span class="rc-figure-no">P1</span><span>原帖封面</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/05.jpg" target="_blank" rel="noopener" aria-label="打开原图：接近合法的反例"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/05.jpg" width="1080" height="573" loading="lazy" decoding="async" alt="接近合法的反例"></a><figcaption><span class="rc-figure-no">P5</span><span>接近合法的反例</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/05.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/06.jpg" target="_blank" rel="noopener" aria-label="打开原图：Validator 伪代码"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/06.jpg" width="1080" height="405" loading="lazy" decoding="async" alt="Validator 伪代码"></a><figcaption><span class="rc-figure-no">P6</span><span>Validator 伪代码</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/06.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/07.jpg" target="_blank" rel="noopener" aria-label="打开原图：Generator 伪代码"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/07.jpg" width="1080" height="523" loading="lazy" decoding="async" alt="Generator 伪代码"></a><figcaption><span class="rc-figure-no">P7</span><span>Generator 伪代码</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/07.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/08.jpg" target="_blank" rel="noopener" aria-label="打开原图：Checker 伪代码"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/08.jpg" width="1019" height="440" loading="lazy" decoding="async" alt="Checker 伪代码"></a><figcaption><span class="rc-figure-no">P8</span><span>Checker 伪代码</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/08.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/autocode-lcb-pro/09.jpg" target="_blank" rel="noopener" aria-label="打开原图：修订流程伪代码"><img class="nolazyload" src="/blog-raincedar/img/xhs/autocode-lcb-pro/09.jpg" width="1080" height="453" loading="lazy" decoding="async" alt="修订流程伪代码"></a><figcaption><span class="rc-figure-no">P9</span><span>修订流程伪代码</span><a href="/blog-raincedar/img/xhs/autocode-lcb-pro/09.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</details>

---

[小红书原帖](https://xhslink.cn/o/9RvvkVZ4uSn)
