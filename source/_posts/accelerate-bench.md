---
title: 作为一作分享 AccelerateBench！
date: 2026-11-17 23:40:00
permalink: 2026/11/29/accelerate-bench/
categories: 人工智能
tags:
  - Coding Agent
  - HPC
top_group_index: 60
cover: https://adastraabyssoque.github.io/blog-raincedar/img/accelerate-bench-cover.svg
description: '为大家介绍自己和朋友们在Hy新完成的Application级别的计算程序优化Benchmark: AccelerateBench'
---

为大家介绍自己和朋友们在Hy新完成的Application级别的计算程序优化Benchmark: AccelerateBench

团队来自多届ASC/SC高性能计算挑战赛的决赛获奖者（The Highest Linpack）和教练，是混元把大家聚在一起[亲一个R]

我们决定将历届各类SC竞赛中的科学计算优化的经典题目抽出来，将巨大的多节点CPU性能的计算问题简化为Agent可以去优化的程序设计，在尽量保留原始题面意图的情况下，设计我们的全新题目, public test & hidden test（普通沙箱轻松跑起来）

我们为Agent提供了完备的Harbor环境以及赛题所指定的应用程序的版本代码，以及详实的输入输出，和一个使用sidecar进行public test的在线服务。在完整的8个小时赛题时间内，Agent需要去完成从分析瓶颈，对齐基线，制定策略，自主测试，以及从测试中优化迭代软件(P2)

我们的赛题品类包含量子计算、分子模拟、流体模拟、IO、生物信息学、通信等AI4S/HPC场景的CPU计算问题(P3/P7)

我们一直很喜欢Program Bench类似的思路，即端到端去看完整的软件流程，也很喜欢MLS/GSO这类Bench大道至简的AI4AI/AI4S的性能优化；因此，Agent最后的score来自于1 - 1/性能优化比，这也使得这个Bench是一个无法被刷到满分的Bench

我们希望这个Bench能够给予大模型无限的上限进行RSI

对于顶尖模型和顶尖harness来说，这样的题依然有难度且有区分度。我们注意到，Anthropic的模型相较于其他品类的模型整整高出了20个pp，他们在HPC方面有了非常强的领先优势。我们同时提供了1.25倍加速比，2倍加速比等信息。(P3/P4)

我们注意到这类题目的可复现性有着比较大的难度，因为硬件亲和性和测试结果有着非常强的关联性，我们在Agent的结果测试中部分采用了交错式CPU时钟比，使得在换机器进行测试时，依旧保留着比较稳定的测试保序（不过还是建议使用推荐的CPU进行测试）

#howto入门ai ，和大家说笑，也是蹭上了 #大Bench理论 [嘻嘻R]，希望在这个混乱的世界中看到一些清晰的，可以参与模型进步的方向。

#Claude #大模型 #Agent #科研 #howto实现一万种vibecoding

---

[小红书原帖](https://www.xiaohongshu.com/explore/6afc7587000000002b002d48) · [项目](https://acceleratebench.com/) · [论文](https://arxiv.org/abs/2611.20882)

## 原帖配图

![原帖 P1](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/accelerate-bench/01.webp)

![原帖 P2](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/accelerate-bench/02.webp)

![原帖 P3](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/accelerate-bench/03.webp)

![原帖 P4](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/accelerate-bench/04.webp)

![原帖 P5](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/accelerate-bench/05.webp)

![原帖 P6](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/accelerate-bench/06.webp)

![原帖 P7](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/accelerate-bench/07.webp)

![原帖 P8](https://adastraabyssoque.github.io/blog-raincedar/img/xhs/accelerate-bench/08.webp)
