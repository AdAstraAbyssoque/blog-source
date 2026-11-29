---
title: "简要阐述ChatGPT的原生Tools"
date: 2026-02-24 00:58:18
categories: 人工智能
tags:
  - 小红书技术笔记
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/chatgpt-native-tools/01.jpg
---

<!-- 转写来源：chatgpt-native-tools/01.jpg–15.jpg；正文按原图顺序连接，移除排版折行和 rednote 水印。原图横向截断的代码以〔原图右侧截断〕标记，不补写不可见内容；自定义表情以〔表情：…〕描述。本文为原文转写，不代表对原文技术说法的核实。 -->

## 如何源源不断说出用ChatGPT比API好用之处

我记得之前看到Kimi的招聘帖子，好像老师们希望大家能够源源不断说出Cursor比ClaudeCode垃圾在哪里，Claude比GPT-5垃圾在哪里，虽然看上去挺段子的，不过确实是一个很好的切口来了解**相对于基模，还有哪些很好的feature是有助于模型更好利用和接受real world的**〔表情：粉色笑脸〕

一个有趣的观察是在开Thinking模式时，GPT-5调用内生Tool的频率比API高得多。于是我们将追问以下两个问题：

1. GPT-5 的工具到底长什么样，有哪些？
2. 相较于GAIA等学术界的Benchmark，他们有何侧重和不同呢？

### GPT-5 Tool List

我们首先来肢解一下Tools，必然分原生不给用户看的Tool和用户可选的工具拓展。

这里我们先讲第一个。我也不算是ChatGPT的特别发烧友，虽然每个月定期上供BTC，但很多功能我是没有用上的，例如ChatGPT/apps(connectors)，这里牵扯出GPT-5在Context层面上加入connectors与否将如何改变Tool上下文的问题。

#### 工具拓展/Apps

其实Apps就像GUI化/鉴权之后的Skills。以ps为例子吧，Photoshop app 在 ChatGPT Apps 体系下表现为一个NameSpace，比较像**api_tool.list_resources{ps{selectionByPrompt,applyEffects,xxx}}**，有一部分是non-human-in-the-loop的，比如滤镜之类的，还有一类是展示GUI给用户，给用户一些块让用户自己滑来滑去调整效果的，这样的好处是一些非常多模态和Weakness的部分可以用工程规避掉，按照human in the loop的思维来增强体验和最终效果。

#### 原生toolcall

我们简单切割一下能够被轻松观测到的ChatGPT的一些行为，包括但不限于web management, file management, sandbox execution, Python, PPT/Word/Excel, image gen，以及一些更有意思的小trick，我们最后讲。简单分析一下。

#### web()

最早我记得GAIA里面分了几个大类，Web browsing, Multi-modality, Coding / Computation, Diverse filetype reading。这么粗糙的分类下Web也分的很糙。

> By the way我锐评一下最近很多做Agent框架的工作，GAIA本身是不限制工具的，但你通过把工具写得很烂来压低Baseline也太抽象了

相比而言产品级的ChatGPT确实分细很多，包括web.search_query, web.open, web.click, web.find,以及一系列细节工具，web.screenshot, web.weather, web.finance, web.sports, web.time, web.image_query。

大体上感知这些工具确实很困难，不过我们可以找个具体实例来演示一下。我们用一个比较稳定的例子来说明(没选X-Bench等，防止数据泄露)：**搜 E2B 的 “secured access” 文档**

> 搜 E2B 的 “secured access” 文档

首先，先 search_query，

```json
{
  "search_query": [
    {
      "q": "site:e2b.dev secured access X-Access-Token",
      "recency": 3650
    }
  ],
  "response_length": "short"
}
```

返回下面的结果

```text
{
  "results": [
    {
      "ref_id": "turnXsearch0",
      "title": "Secured access (E2B docs)",
      "url": "https://e2b.dev/docs/sandbox/secured-access",
      "content_type": "text/html",
      "snippet": "Each call ... must include header `X-Access-Token` ... token return〔原图右侧截断〕
    },
    {
      "ref_id": "turnXsearch1",
      "title": "API key / Access token (E2B docs)",
      "url": "https://e2b.dev/docs/api-key",
      "content_type": "text/html",
      "snippet": "Set `E2B_ACCESS_TOKEN` ... useful for CI/CD ... (truncated)"
    }
  ],
  "meta": {
    "response_length": "short",
    "engine": "xxxx",
    "timing_ms": "xxxx"
  }
}
```

这一步搜到的核心命中之一就是 E2B 官方文档的 `secured-access` 页面（下面第二步它直接用 URL 打开，不依赖内部 ref_id，也可以web.click）。

```json
{
  "open": [
    { "ref_id": "https://e2b.dev/docs/sandbox/secured-access", "lineno": null }
  ],
  "find": [
    {
      "ref_id": "https://e2b.dev/docs/sandbox/secured-access",
      "pattern": "X-Access-Token"
    },
    {
      "ref_id": "https://e2b.dev/docs/sandbox/secured-access",
      "pattern": "Disabling"
    }
  ],
  "response_length": "short"
}
```

返回

```text
{
  "open": [
    {
      "ref_id": "turnXview0",
      "content_type": "text/html",
      "total_lines": 213,
      "excerpt": [
        { "lineno": 164, "text": "Supported versions ... (truncated)" },
        { "lineno": 166, "text": "Starting with SDK version v2.0.0, ... enabled by de〔原图右侧截断〕
      ]
    }
  ],
  "find": [
    {
      "pattern": "X-Access-Token",
      "matches": [
        {
          "lineno": 170,
          "text": "Each call ... include header `X-Access-Token` ... returned during 〔原图右侧截断〕
        }
      ]
    },
    {
      "pattern": "Disabling",
      "matches": [
        {
          "lineno": 176,
          "text": "Disabling secured access is discouraged ... security vulnerabiliti〔原图右侧截断〕
        }
      ]
    }
  ],
  "meta": { "timing_ms": "xxxx" }
}
```

总而言之，有一些很有意思的点：

1. 一次调用里可以有多种动作（search/open/find/screenshot...）
2. 每一步返回都会给一个可复用的引用 id
3. `open` 的结果是按行（或按块）可定位的，`find` 给你命中位置 + 命中文本片段
4. 可以往下继续接web.click
5. 他请求的结果返回的长度是可控的，有long/short/mid几个选项

诶这就有意思了。我们来横向对比一下，几种web agent的实现方式，

a. DOM-tree的

b. a11y的

c. GUI化的

其实这些都不是ChatGPT的实践方式，当GPT真正去open一个网页的时候，其实返回的是一个类Markdown文档。

我很早之前写过一个微型demo，改了一下rust的agentbrowser，简单测了一下效果，感觉很不错，**AdAstraAbyssoque/agent-browser**欢迎star（虽然我没维护了，改动太多合并不进main branch）。其实它的返回更类似于下面这种：

```markdown
# Introducing Gemini 2.5 Computer Use Model
> Oct 07, 2025 | 6 min read | [Innovation & AI][L3]

## Executive Summary
Google launches the **Gemini 2.5 Computer Use** model via API. Built on Gemini 2.5 Pro, i〔原图右侧截断〕

## Key Capabilities
* **Action Loop:** Operates via a `computer_use` tool that processes screenshots and acti〔原图右侧截断〕
* **Optimization:** Primarily optimized for web browsers; mobile support in preview.
* **Performance:** Outperforms alternatives on benchmarks like *Online-Mind2Web*.

## Safety Guardrails
* **Per-step service:** Out-of-model inference check before execution.
* **Developer controls:** Ability to restrict high-risk actions (e.g., CAPTCHA bypassing)

---
### Source Links
[L3] https://blog.google/innovation-and-ai/
[L11] http://ai.google.dev/gemini-api/docs/computer-use
[L25] http://gemini.browserbase.com/
```

一个直觉是越贴合LLM的训练文本的方法其实效果越好，因为我懒得给你训奇奇怪怪的返回格式进pretrain。当然还有一些邪道方法，比如过一遍markitdown啥的，或者搞一个小模型专门polish文本。总之是符合这个第一性原理的。

另外我们需要注意context压缩，比如上面想访问的话直接web.click[L3]即可，非常优雅。

> 一些web的其他妙妙工具

> `web.screenshot` 一个显著可以使用的场景就是PDF Reading，比如找到Google Scholar的某文献之后需要web.find到那一页然后看全文。

> `web.image_query`这个就像豆包返回抖音一样，搜完底下轮播广告。

> `web.weather`：天气

> `web.finance`：股票/加密货币

> `web.sports`：赛程/比分/战绩

> `web.time`：时区时间

#### file_search()

- `file_search.msearch`：在用户上传文件（以及已连接源，如有）做全文/语义检索

检索方法我不赘述了，bm25和embedding只是小东西，我们Graph-RAG有更大的天〔表情：星星眼〕

- `file_search.mclick`：展开某段命中上下文，定位更完整内容

> 适用：给了 PDF/Doc/代码仓片段/日志，在里面找答案、要点，核对一段话。

#### container()

这里沙箱是断网的，我们的目的是TIR，不是Agent。

**运行命令与脚本**

- `container.exec`：执行命令，比如说 `ls`/`grep`/`sed`/`awk`/`jq`/`tar`/`unzip`/`git`
- `container.feed_chars`：给交互式会话喂输入，比如 REPL、需要输入的 CLI, TUI

**文件与资源操作**

- `container.download`：把给定 URL 下载到沙盒文件系统
- `container.open_image`：把沙盒路径中的图片直接打开看

沙盒适用场景，就是复现实验的小 demo、解析日志、批量改文本、跑基准脚本，或者做数据清洗与格式转换，抑或是生成文件：图片、PDF、docx、xlsx、pptx，配合文档工具

#### Python()

可以讨论一下，因为我也不懂为啥专门python要列一个工具出来。可能是因为这里的python的包比较齐全？

- `python`内部分析，看不到展示
- `python_user_visible`可视化/导出，总之出现这个用户能在UI界面获得反馈，这家伙执行python了

> 一个经典的路线差不多应该是file_search 定位数据 → python_user_visible 画图 → 产出 xlsx/pdf

#### Office

这里是通称了，大概就是GDPval里面要用的那些东西。

1. Word（.docx，python-docx）

读/写/改 Word：标题层级、样式、表格、页眉页脚、批注式修改

2. PDF（reportlab）

程序化生成 PDF（排版、表格、简单图形、分页等）

3. Excel（openpyxl / artifact_tool）

生成带格式、公式、数据验证的 xlsx；适合报表、对账表、可复用模板

4. PPT（pptxgenjs）

生成演示稿：版式、图表、配图、主题样式

**比较搞笑是有一个 `artifact_handoff.prepare_artifact_generation`，可能是他们没自动写init，要agent在启动的时候自己执行一下。**

#### Image Audit

1. `image_gen` 修图，无需多言。语义级编辑
2. PIL: 其实我觉得PIL还挺有意思的，因为从o3开始图寻开始火了之后，大家都会用PIL做题，比如切一切之类的，豆包也做了这个。

#### personal_context()

- `personal_context.search` 回忆一下对话里沉淀的偏好/背景/约束条件，毕竟大多人把ChatGPT当Agent用了，上来就是上次我给你的那个题/东西.

#### Automations

- `automations.create` 创建提醒、周期性任务、定期检查并通知（是的，你的GPT可以每天 9 点推送你的大饼又跌了10%）
- `automations.update` / `automations.list` 修改、列出已有自动化任务

#### Connecter

- Calendar `gcal.*` `gcal.search_events` / `gcal.read_event`：查日程、读事件详情
- Gmail `gmail.*` `gmail.search_email_ids` / `gmail.batch_read_email`：搜索、读取邮件
- Contacts `gcontacts.*` `gcontacts.search_contacts`：查联系人

单向的啊，我估计是直接用的Google API。

#### 乌七八糟的功能

- `user_settings.get_user_settings` 查询可改项与允许值
- `user_settings.set_setting` 修改：外观（light/dark/system）、强调色、人格预设
- `summary_reader.read` 当user 要求解释推导过程时，读取可共享的推理摘要（受控的推理回看）
- `api_tool.list_resources` 列出当前可调用的外部工具/资源（相当于工具目录）
- `api_tool.call_tool` 调用外部工具（例如某些图像/生产力工具链）

### GAIA, ChatGPT

相较于GAIA等学术界的Benchmark，他们有何侧重和不同？

〔表情：打瞌睡 × 3〕

我不打算现在写了，兴尽而归（bushi）

### Limitations

虽然我们主要说ToolCall的好处，但是介于名字叫**GPT-5比API好**这个看上去挺绝对的观点，还是得说GPT-5的外界约束是远大于API的，不仅包括对于商业化/法规的规避，在Prompt中要求他合理输出各种实体的标识，也包括安全上的防御。

<details class="rc-supplement rc-xhs-caption">
<summary>小红书配文（导读）</summary>

<p data-xhs-body="true" class="rc-lead">春节收假啦！祝大家开工大吉，开学快乐，ACL好分，ICML接暖心审稿人，COLM idea全都work&#91;烟花R&#93;</p>

<p data-xhs-body="true">其实很早之前就已经写好了初稿，但是直到现在才排的版，排版系统永远是我的痛&#91;扯脸H&#93;</p>

<p data-xhs-body="true">我第一次玩ChatGPT是在22年的12月，那时候还很难注册账号，找了一个第三方的Mock站点，用他们转发的接口玩了玩，那个时候ChatGPT真的是胡言乱语的小孩。如果说那个时候的faithfulness大概是30&#37; 的样子，那现在的ChatGPT在接入各种web工具之后，其实已经到达75&#37; 的样子，当然也得看不同的领域的训练数据多少。</p>

<p data-xhs-body="true">我一月底开始玩OpenClaw，Mac mini崩了一次又一次，老是它自己把自己搞崩，越深入越发现，不同的模型展现出的自我意识和自驱力其实是不一样的，这一点，Claude做的真的很好。所以大家玩OC或者其他的领域，总是喜欢用Claude，而不是ChatGPT。</p>

<p data-xhs-body="true">但我依旧相信ChatGPT的创新能力和产品能力。虽然很多时候，oai老是做出一些令用户疑惑的动作。来自于它的工作里面，其实包含了很多至今仍未开源的，和至今仍未被别人发现的一些insight，ChatGPT有，Anthropic有，但我很难确认其他。</p>

<p data-xhs-body="true">说回国内，豆包应该是国内模型公司里面支持工具最全的一家，整体感觉豆包的RAG水平和search水平已经是全球前列了，这点元宝就没有很好嵌合微信的公众号搜索之类的，需要批评&#91;扯脸H&#93;之前让豆包做了一道GAIA的题，本来以为它会老老实实在Google Scholar里面搜好，把PDF下载下来，读PDF找到各种数据，然后做数据分析。但我是真的没想到seed佬们直接把各种各样的arxiv PDF库全都干进RAG里面了，豆包能收回的返回，其实异常精准&#91;皱眉R&#93;</p>

<p data-xhs-body="true">不过元宝有一个好处，就是公众号永远有一些非常有意思且独特的context，这些context不会在其他任何地方出现，比如各种攻略。对于字节和阿里来说，可能自己拿到的多模态信息更多，而非纯文本信息。（说起来还挺佩服Gemini全模态的，虽然至今不知道Gemini全模态是单一模型还是Agent Sys）</p>

<p data-xhs-body="true">总之，对ChatGPT产品的一种好奇心造就了这篇analysis，中间肯定有一些错误和错漏，因为我做事情很多都是黑盒做的，希望大家谅解，更希望从中找到一些有意思的地方和insight，也可以多多讨论和合作，向各位大佬学习了&#91;皱眉R&#93;</p>

<p data-xhs-body="true" class="rc-original-tags">&#35;大模型&#91;话题&#93;&#35;  &#35;PhD&#91;话题&#93;&#35; &#35;Agent&#91;话题&#93;&#35;  &#35;LLM&#91;话题&#93;&#35;  &#35;ai&#91;话题&#93;&#35;  &#35;research&#91;话题&#93;&#35; &#35;写论文的精神状态&#91;话题&#93;&#35;</p>

</details>

<details class="rc-supplement rc-original-scans">
<summary>小红书原图 <span>15 张</span></summary>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/01.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 1 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/01.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 1 页"></a><figcaption><span class="rc-figure-no">P1</span><span>长文原图 · 第 1 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/01.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/02.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 2 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/02.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 2 页"></a><figcaption><span class="rc-figure-no">P2</span><span>长文原图 · 第 2 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/02.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/03.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 3 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/03.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 3 页"></a><figcaption><span class="rc-figure-no">P3</span><span>长文原图 · 第 3 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/03.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/04.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 4 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/04.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 4 页"></a><figcaption><span class="rc-figure-no">P4</span><span>长文原图 · 第 4 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/04.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/05.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 5 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/05.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 5 页"></a><figcaption><span class="rc-figure-no">P5</span><span>长文原图 · 第 5 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/05.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/06.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 6 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/06.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 6 页"></a><figcaption><span class="rc-figure-no">P6</span><span>长文原图 · 第 6 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/06.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/07.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 7 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/07.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 7 页"></a><figcaption><span class="rc-figure-no">P7</span><span>长文原图 · 第 7 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/07.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/08.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 8 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/08.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 8 页"></a><figcaption><span class="rc-figure-no">P8</span><span>长文原图 · 第 8 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/08.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/09.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 9 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/09.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 9 页"></a><figcaption><span class="rc-figure-no">P9</span><span>长文原图 · 第 9 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/09.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/10.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 10 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/10.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 10 页"></a><figcaption><span class="rc-figure-no">P10</span><span>长文原图 · 第 10 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/10.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/11.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 11 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/11.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 11 页"></a><figcaption><span class="rc-figure-no">P11</span><span>长文原图 · 第 11 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/11.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/12.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 12 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/12.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 12 页"></a><figcaption><span class="rc-figure-no">P12</span><span>长文原图 · 第 12 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/12.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/13.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 13 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/13.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 13 页"></a><figcaption><span class="rc-figure-no">P13</span><span>长文原图 · 第 13 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/13.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/14.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 14 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/14.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 14 页"></a><figcaption><span class="rc-figure-no">P14</span><span>长文原图 · 第 14 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/14.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

<figure class="rc-figure"><a class="rc-figure-original" href="/blog-raincedar/img/xhs/chatgpt-native-tools/15.jpg" target="_blank" rel="noopener" aria-label="打开原图：长文原图 · 第 15 页"><img class="nolazyload" src="/blog-raincedar/img/xhs/chatgpt-native-tools/15.jpg" width="1080" height="1800" loading="lazy" decoding="async" alt="长文原图 · 第 15 页"></a><figcaption><span class="rc-figure-no">P15</span><span>长文原图 · 第 15 页</span><a href="/blog-raincedar/img/xhs/chatgpt-native-tools/15.jpg" target="_blank" rel="noopener">原图 ↗</a></figcaption></figure>

</details>

---

[小红书原帖](https://xhslink.cn/o/2oK3HnOLU0j)
