---
title: "大三一作 ICML+1！Agentic 逻辑数据合成"
date: 2026-05-01 03:09:00
categories: 人工智能
tags:
  - 小红书技术笔记
top_group_index: 56
cover: https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/02.webp
---

是第一篇一作！（已经荒了好一会了）

在腾讯混元 HY 做的一篇工作，感谢已然四散的各位作者们也感谢没有撤稿重投COLM的自己…（代码和论文已开源arxiv!）

有开心也有超级郁闷的点…

超级感谢认真审稿的2分和3分老师，指出了paper实现需要补充的很多细节，也成功在rebuttal 期间利用仅有的一批资源跑完了补充实验…也打动了2分的老师提分到4分并狠狠站我🥺

也感谢AC愿意捞起这篇boardline(4443) 的paper…感谢老师对new idea的认可

但另一篇4分的三作 paper反而没有收到好消息…从没有看到inperson确认就开始纠结…感觉很逆天和心疼[完啦R]

整体来说本篇paper提出了一种完整的基于A gent的数据合成方案，用于合成高质量高难度的LLM纯推理数据集，可增强私有数据集效果，也可基于现有数据集进行迭代和增强（感谢Seed Enigmata），并提升模型的reasoning能力（泛化，包括数学与推理，大概5pp+吧），做了很多消融证明Full Agent Automatic的有效性。（当然这个东东按现在的搞法得用Agent SDK重写一遍，加上一些优化的trick）

论文内容见图…

蛮有意思的是，我们仅用逻辑数据集此前很少学术界 Paper复现的 了R1的 Grokking现象…(P5)

当然确实做的还不太完美，比如随着自己对基模认识的加深，发现框架的稳定性和局限性(其实有更好的第一性原理)不够，以及Opus己出，很多节点可以换更好的实现[完啦R]本人依然怀念那个没有AgentSDK手搓Agent的时代，用了(前) AI lab 方老师的框架…

超级感动地哭了😭孩子苦了太久了，感谢那一点点运气对曾经努力的馈赠

欢迎老师们批评指正[完啦R]也小小期望一下Hy3.x能更好，孩子能去一趟首尔就更好了…

#大模型 #Agent #ICML #LLM #Reasoning #混元 #腾讯 #青云计划

---

[小红书原帖](https://www.xiaohongshu.com/explore/69f3a8f8000000003502d615)

> P1 为审稿后台截图，保留在小红书原帖。

## 原帖配图

![原帖 P2](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/02.webp)

![原帖 P3](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/03.webp)

![原帖 P4](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/04.webp)

![原帖 P5](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/05.webp)

![原帖 P6](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/06.webp)

![原帖 P7](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/07.webp)

![原帖 P8](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/sslogic-icml/08.webp)
