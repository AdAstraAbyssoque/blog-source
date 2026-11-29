---
title: "我没有逆向豆包手机，但我想说点什么"
date: 2025-12-06 23:37:26
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/doubao-phone/01.jpg
---

<p data-xhs-body="true" class="rc-lead">发完上面的TechnicalReport，单纯以一个LLM方向搞点小学术的实习工程师（虽然还在挣扎Paper，在找27fall的博）的身份聊两句。</p>

<p data-xhs-body="true">这两天网上对这手机的争议挺大，核心都在隐私和监控上。说实话，我不意外，大众对AI的恐惧来自于不可控的黑盒。但作为一个天天跟Data和Model打交道的人，我了解它的流程和架构后，心情其实挺复杂的。</p>

<h2 data-xhs-body="true">1&#46;极致工程</h2>

<p data-xhs-body="true">我们在Lab里跑AgentBench，环境是纯净的，网页结构是清晰的（当然也不一定，老是遇到打断怎么说）字节面对的是Android的乱七八糟的弹窗，不规范的View，诡异的后台保活（搞过前端，我写的&#91;大便R&#93;自己还是清楚的）</p>

<p data-xhs-body="true">为了让Agent能跑通，在Framework层搞了虚拟显示和输入隔离。这种为了解决“DirtyWork”而做的OS级魔改，很多时候我觉得字节还得是字节&#91;捂脸R&#93;</p>

<h2 data-xhs-body="true">2&#46;关于偷窥</h2>

<p data-xhs-body="true">很多人觉得手机在24小时录屏。</p>

<p data-xhs-body="true">但在技术上，On&#45;deviceInference的功耗是骗不了人的。如果它真的一直在跑VLM分析你的屏幕，你的手机半天就烫得能煎蛋了（实际上他跑的时候确实可以煎蛋&#91;再见R&#93;）</p>

<p data-xhs-body="true">测试结果也看到了，它的视觉是按需的，而且做了严格的Activity&#45;levelFiltering（看不到悬浮窗）。从架构设计上看，它在努力隔离。技术上，它确实做到了目前的PrivacyEngineering比较好的实现。</p>

<h2 data-xhs-body="true">3&#46;技术信任不等于商业信任</h2>

<p data-xhs-body="true">我认可它的代码逻辑是安全的：它有隔离、有熔断、有本地化处理。</p>

<p data-xhs-body="true">但我也理解大家的质疑：代码是干净的，但掌握代码的人呢？</p>

<p data-xhs-body="true">这是一个无解的社会学问题。我的Trade&#45;off很简单：如果它能帮我处理掉80&#37;的琐事，我愿意让渡一部分经过脱敏的、非核心隐私的数据。</p>

<p data-xhs-body="true">毕竟，比起被无良App偷偷传通讯录，后台悄咪咪利用漏洞查我信息，我更愿意把数据交给一个有着严格RAG机制和系统级隔离的Agent。</p>

<h2 data-xhs-body="true">4&#46;为什么我还在用？</h2>

<p data-xhs-body="true">因为它让我感觉Reasoning走出了Paper。</p>

<p data-xhs-body="true">当我看它在Outlook挂掉后，自己思考了一下然后转头去读列表预览时，那种感觉很奇妙。它不再是一个只会执行click&#40;x&#44;y&#41;的傻脚本，它开始有一点点韧性了&#91;萌萌哒R&#93;</p>

<p data-xhs-body="true">对于我们这种做Research的人来说，这台手机不是一个消费品，它更像是一个工业界的SOTADemo。它并不完美，经常1s的等待甚至有点蠢，但它Work了。</p>

<p data-xhs-body="true">这就是未来。不管你怕不怕，它都来了。</p>

<p data-xhs-body="true" class="rc-original-tags">&#35;research&#91;话题&#93;&#35; &#35;豆包手机&#91;话题&#93;&#35; &#35;豆包&#91;话题&#93;&#35; &#35;LLM&#91;话题&#93;&#35; &#35;Agent&#91;话题&#93;&#35; &#35;Reasoning&#91;话题&#93;&#35; &#35;大模型&#91;话题&#93;&#35; &#35;深度测评&#91;话题&#93;&#35;</p>

<p data-xhs-body="true">末尾留一个投票给大家，因为我的推主要面向researchers，也想看看大家反馈</p>

<h2>技术报告原图</h2>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 1 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/01.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 1 页"></a><figcaption><span class="rc-figure-no">P1</span><span>技术报告原图 · 第 1 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<details class="rc-supplement"><summary>继续阅读原图 <span>7 张</span></summary>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/02.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 2 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/02.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 2 页"></a><figcaption><span class="rc-figure-no">P2</span><span>技术报告原图 · 第 2 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/02.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/03.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 3 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/03.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 3 页"></a><figcaption><span class="rc-figure-no">P3</span><span>技术报告原图 · 第 3 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/03.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/04.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 4 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/04.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 4 页"></a><figcaption><span class="rc-figure-no">P4</span><span>技术报告原图 · 第 4 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/04.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/05.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 5 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/05.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 5 页"></a><figcaption><span class="rc-figure-no">P5</span><span>技术报告原图 · 第 5 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/05.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/06.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 6 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/06.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 6 页"></a><figcaption><span class="rc-figure-no">P6</span><span>技术报告原图 · 第 6 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/06.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/07.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 7 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/07.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 7 页"></a><figcaption><span class="rc-figure-no">P7</span><span>技术报告原图 · 第 7 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/07.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/08.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 8 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/08.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 8 页"></a><figcaption><span class="rc-figure-no">P8</span><span>技术报告原图 · 第 8 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/08.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>
</details>

---

[小红书原帖](https://xhslink.cn/o/36xYcQbkYIw)
