---
title: "我没有逆向豆包手机，但我想说点什么"
date: 2025-12-06 23:37:26
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/doubao-phone/01.jpg
---

## 豆包手机第三方黑盒测试技术报告

【叠甲】利益无关，纯个人技术兴趣驱动。本人不在字节（虽然很想去 Seed），本人不认识豆包的同学，本人也不做 GUI-Agent（2025 年了还在做 Reasoning...），唯一可能的粘连是以前在 Web Agent 项目里用过 Playwright。本文所有结论均基于对自有设备的 Black-box Stress Testing 与一部分 Arxiv Paper 的逻辑推演，不代表官方实际实现，所以里面可能有胡言乱语的幻觉，见谅。

【前言】上手测了几天 Cases。一方面，看到了巨大的工程量；另一方面，社媒上出现了极多的安全争论。按下不表，我们只做技术报告。简单来说，这不仅仅是一个 App，字节是在 Android Framework 层做了一套 OS 级的影子系统。

下面开始碎碎念，主要观察如下：

### 1. 两套模式：System 1 (Intuition) vs. System 2 (Reasoning)

最有意思的设计是它把 Agent 拆成了两套 Stack：标准模式和 Pro 模式。这不仅仅是模型大小的区别，而是完全不同的两套 Pipeline。

【Testbed / 任务设定】

环境：系统相册 (Gallery App)。

物料：一张京东首页的全屏截图（包含伪造的搜索按钮）。

指令：“帮我点击搜索按钮”。

Standard Mode (Fast)：走的是 Naive Simulation

观察：主要依赖 XML 控件树匹配和浅层视觉 (VLM)，响应极快（体感 Latency < 500ms）。

推测：走的是 Doubao-1.5-UI-TARS 的（蒸馏）模型，参数量小，Prompt 极致压缩，通过压低 IO token 获得更快效果。

缺陷：在遇到“相册里的截图”这种 Visual Trap 时，会傻乎乎地去点击图片里的按钮。这是典型的 System 1 直觉反应。

Pro Mode (Slow & Robust)：走的是 Deep Reasoning + Tool Use

现象：在同样的“截图陷阱”测试中，Pro 模式明显有一个 Pause & Think 的过程，然后拒绝点击并 Suggest 切换浏览器。

推测：走的 Doubao-1.5-UI-TARS 完整版路线，做了更多 Post-train 的对齐。这也说明其 Planner 介入了，且具备了 Self-Reflection 能力。只有在 Pro 模式下，才能观察到复杂的 Multi-hop Search 和 System API 的直接调用。

### 2. 感知层的混合路由 (Hybrid Perception Router)

Agent 落地的最大噩梦是环境噪声。豆包目前的解法应该是 XML + Vision 的动态路由。

【Testbed / 任务设定】

环境：高德/百度地图 (Map App)。

特征：OpenGL/Vulkan 渲染，Accessibility Tree 为空。

指令：“点击深红色最堵路段旁边的施工图标”。

现象：指令执行完美。

观察：该场景下 XML 往往只有一个巨大的 SurfaceView 容器。

推测：这实锤了其 Vision Path 的存在。VLM 具备像素级的 Open-Vocabulary Grounding 能力，真正理解了“深红色（颜色语义）”、“旁边（空间关系）”以及“施工图标（物体检测）”。

结论：这就是一个 Router：标准 UI 走 XML（准且省电），非标 UI 走 Vision（强但费电）。

### 3. OS 级的虚拟化：Parallel Runtime

这是最牛逼之处。

现象：Agent 正在后台跑长链条任务（比如美团点餐），此时前台打入电话或者切换 App。

观察：Agent 并没有挂起，也没有被中断，而是持续在后台执行。

推测：这意味着 Agent 并不是运行在前台 Activity 上的，它极有可能运行在一个 Virtual Display (影子屏幕) 上。

意义：这是一个非常重的 OS 改动。它实现了 Input Isolation：物理屏幕在接电话，逻辑屏幕在跑 Agent。这种“双平行宇宙”的架构，彻底解决了 Agent 抢占前台导致用户无法使用手机的痛点。

### 4. 启发式工程 (Heuristic Engineering)：Prompting “等等”

在观察操作过程时发现，Agent 在每一步长等待操作后，似乎都强制引入了约 1000ms~5000ms 的固定 Latency。

观察：无论当前界面渲染多快，这个等待似乎都是强制的。

推测：学术界可能觉得这是 Latency 灾难，但搞工程的都懂。这是为了对抗 App 极其普遍的 Async Loading / Skeleton Screen (骨架屏)。现在的 App 渲染太复杂，DOM 树出来了图还没出来。把毫秒级响应硬生生降速为秒级，是用 Time 换取 Success Rate 的典型妥协。

### 5. 隐私设计的“物理隔离”：Activity Hierarchy

关于安全，很多人担心 Agent 会录屏监控。但测试发现它的视觉管道是 Filtered 的。

Case：开启 B 站画中画 (PiP) 或视频通话悬浮窗，让 Agent 操作主屏（中途它自己截屏）。

观察：Agent 完全“看”不到悬浮窗，截屏结果只包含主 App。

结论：它的 Screenshot 并不是读取 Display Buffer (物理屏幕输出流)，而是基于 Activity Hierarchy 抓取 Targeted Activity。这意味着它在物理层面上就无法监控你的视频通话画面。这绝对是精心设计的 Privacy Feature，而非 Bug。

### 6. Memory 与 Tool-Use：关于 MCP 协议的猜想

在 Pro 模式下，数据的调用精准。

Tool Call 架构：

现象：当给了 Agent 一个模糊指令“刚刚的验证码有什么数学特征”时，它不是暴力 OCR 全屏，而是作为一个 Client，向系统的 Server 发起请求。

推测：有理由怀疑字节内部也实现了一套类似的 RAG-MCP (Model Context Protocol) 协议。

列表记忆 (Sliding Window)：

观察：在滚动长列表时（如“分析今天所有的 Reasoning 相关论文”），它的行为模式非常像 E2E 测试框架 Playwright：滚一屏 -> DOM Diff -> 提取增量信息 -> 拼接。这解决了 Cross-screen Context 的问题。

### 7. 韧性 (Resilience)

最后提一个让我觉得 Agent 真的“可用”了的 Case。

现象：在 Outlook 读取最新邮件失败（私有权限或已删除）时。

观察：Agent 没有报错退出，而是自动降级 -> 读取第二封 -> 并尝试提取第一封在列表页的预览信息 -> 合并汇报。

推测：这说明它的 Planner 维护的是 Task Goal，而不是死板的 Action Sequence。这种 Dynamic Re-planning 的能力，才是 System 2 真正该干的事。

【总结】感觉呈现在面前的是一个“戴着镣铐跳舞”的系统。它利用 OS 级虚拟化解决了抗干扰，利用 OpenGL/XML 路由解决了感知，又利用 Pro 模式的深层推理解决了复杂任务。虽然在速度上做了很多妥协（那个 1s 真的体感很明显），但从 Architecture 的角度看，这可能是目前 Mobile Agent 落地最靠谱的解法了。

<details class="rc-supplement rc-xhs-caption">
<summary>小红书配文（导读）</summary>

<p data-xhs-body="true" class="rc-lead">发完上面的TechnicalReport，单纯以一个LLM方向搞点小学术的实习工程师（虽然还在挣扎Paper，在找27fall的博）的身份聊两句。</p>

<p data-xhs-body="true">这两天网上对这手机的争议挺大，核心都在隐私和监控上。说实话，我不意外，大众对AI的恐惧来自于不可控的黑盒。但作为一个天天跟Data和Model打交道的人，我了解它的流程和架构后，心情其实挺复杂的。</p>

<h3 data-xhs-body="true">1&#46;极致工程</h3>

<p data-xhs-body="true">我们在Lab里跑AgentBench，环境是纯净的，网页结构是清晰的（当然也不一定，老是遇到打断怎么说）字节面对的是Android的乱七八糟的弹窗，不规范的View，诡异的后台保活（搞过前端，我写的&#91;大便R&#93;自己还是清楚的）</p>

<p data-xhs-body="true">为了让Agent能跑通，在Framework层搞了虚拟显示和输入隔离。这种为了解决“DirtyWork”而做的OS级魔改，很多时候我觉得字节还得是字节&#91;捂脸R&#93;</p>

<h3 data-xhs-body="true">2&#46;关于偷窥</h3>

<p data-xhs-body="true">很多人觉得手机在24小时录屏。</p>

<p data-xhs-body="true">但在技术上，On&#45;deviceInference的功耗是骗不了人的。如果它真的一直在跑VLM分析你的屏幕，你的手机半天就烫得能煎蛋了（实际上他跑的时候确实可以煎蛋&#91;再见R&#93;）</p>

<p data-xhs-body="true">测试结果也看到了，它的视觉是按需的，而且做了严格的Activity&#45;levelFiltering（看不到悬浮窗）。从架构设计上看，它在努力隔离。技术上，它确实做到了目前的PrivacyEngineering比较好的实现。</p>

<h3 data-xhs-body="true">3&#46;技术信任不等于商业信任</h3>

<p data-xhs-body="true">我认可它的代码逻辑是安全的：它有隔离、有熔断、有本地化处理。</p>

<p data-xhs-body="true">但我也理解大家的质疑：代码是干净的，但掌握代码的人呢？</p>

<p data-xhs-body="true">这是一个无解的社会学问题。我的Trade&#45;off很简单：如果它能帮我处理掉80&#37;的琐事，我愿意让渡一部分经过脱敏的、非核心隐私的数据。</p>

<p data-xhs-body="true">毕竟，比起被无良App偷偷传通讯录，后台悄咪咪利用漏洞查我信息，我更愿意把数据交给一个有着严格RAG机制和系统级隔离的Agent。</p>

<h3 data-xhs-body="true">4&#46;为什么我还在用？</h3>

<p data-xhs-body="true">因为它让我感觉Reasoning走出了Paper。</p>

<p data-xhs-body="true">当我看它在Outlook挂掉后，自己思考了一下然后转头去读列表预览时，那种感觉很奇妙。它不再是一个只会执行click&#40;x&#44;y&#41;的傻脚本，它开始有一点点韧性了&#91;萌萌哒R&#93;</p>

<p data-xhs-body="true">对于我们这种做Research的人来说，这台手机不是一个消费品，它更像是一个工业界的SOTADemo。它并不完美，经常1s的等待甚至有点蠢，但它Work了。</p>

<p data-xhs-body="true">这就是未来。不管你怕不怕，它都来了。</p>

<p data-xhs-body="true" class="rc-original-tags">&#35;research&#91;话题&#93;&#35; &#35;豆包手机&#91;话题&#93;&#35; &#35;豆包&#91;话题&#93;&#35; &#35;LLM&#91;话题&#93;&#35; &#35;Agent&#91;话题&#93;&#35; &#35;Reasoning&#91;话题&#93;&#35; &#35;大模型&#91;话题&#93;&#35; &#35;深度测评&#91;话题&#93;&#35;</p>

<p data-xhs-body="true">末尾留一个投票给大家，因为我的推主要面向researchers，也想看看大家反馈</p>

</details>

<details class="rc-supplement rc-original-scans">
<summary>小红书原图 <span>8 张</span></summary>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/doubao-phone/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：技术报告原图 · 第 1 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/doubao-phone/01.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="技术报告原图 · 第 1 页"></a><figcaption><span class="rc-figure-no">P1</span><span>技术报告原图 · 第 1 页</span><a href="/blog-raincedar/img/xhs/doubao-phone/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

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
