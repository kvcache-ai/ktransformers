# KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning

[English](README.md) · [arXiv:2612.13730](https://arxiv.org/abs/2612.13730) · [arXiv PDF](https://arxiv.org/pdf/2612.13730) · [微调 Cookbook](https://github.com/kvcache-ai/ktransformers/blob/main/doc/zh/KTransformers-Fine-Tuning_Cookbook_zh.md) · [引用](#引用)

Peilin Li, Xingxing Hao, Hongbo Kang, Hongtao Chen, Weiyu Xie, Yujie Yang, Bowen Wu, Yaowei Zheng, Huanming Shen, Qingliang Ou, Boxin Zhang, Jingqi Tang, Ziwei Yuan, Jianwei Dong, Jiaheng Dai, Dongdong Kuang, Zhangchi Feng, Qianrui Yang, Shaoyuan Chen, Jiahao Wang, Yaochen Han, Yuening Zhu, Jiaqi Liao, Xianglin Chen, Zhiyuan Ai, Yongwei Wu, Mingxing Zhang。

通讯作者：Mingxing Zhang。

[仓库中的 PDF](ktransformers-finetune.pdf) 和引用对应 2026 年 12 月 12 日的 arXiv v2。下方简介和图件沿用 10 月 10 日的 [GitHub 预印本 paper-ktft-v1.1](https://raw.githubusercontent.com/kvcache-ai/ktransformers/paper-ktft-v1.1/papers/kt-ft/ktransformers-finetune.pdf)。

**KTransformers-FineTune（KT-FT）让超大 MoE 模型的本地微调拥有更低的显存门槛和更高的训练效率。** MoE 的稀疏激活减少了计算量，offload 范式仍需经 PCIe 搬运大量专家权重。KT-FT 让计算靠近数据：由 CPU 执行路由专家、GPU 执行注意力，形成 Co-computation 范式。但传统 PyTorch+OneDNN 实现的 CPU 计算效率不足，难以满足较长上下文的微调吞吐需求。KT-FT 通过贯穿不同设备、不同阶段的布局优化，以及应对专家负载不均的动态调度，将协同计算的潜力转化为实际训练效率。

在论文评测中，KT-FT 的微调吞吐达到所比较 offload 系统的 **2.5–21.2 倍**，并支持最长 **128K token 上下文**。配合主机 CPU 与充足内存，仅需 **16GB GPU 显存**，即可对 **671B 参数的 DeepSeek 模型进行 BF16、2K 上下文的 LoRA 微调**。

LoRA Experts 将剩余显存用于共享的模型适配路径，通过系统-算法 co-design 加快收敛并改善最终质量。**通过与 LlamaFactory 团队合作，这套能力已接入成熟的微调生态**：LlamaFactory 承接数据处理与训练流程，KT-FT 提供底层异构加速，让研究者和企业沿用熟悉的工作流，在本地完成私有数据上的大模型定制。

## 论文图件

![Offload 与 CPU-GPU 协同计算范式](assets/offload-vs-co-compute.png)

*图 1：MoE 微调中的 offload 与 CPU-GPU 协同计算范式。*

![端到端微调吞吐量](assets/end-to-end-throughput.png)

*图 8：论文中的端到端微调吞吐量。*

## 引用

[下载 CITATION.bib](CITATION.bib) · [从 arXiv 导出 BibTeX](https://arxiv.org/bibtex/2612.13730)

```bibtex
@misc{li2026ktft,
      title={KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning},
      author={Peilin Li and Xingxing Hao and Hongbo Kang and Hongtao Chen and Weiyu Xie and Yujie Yang and Bowen Wu and Yaowei Zheng and Huanming Shen and Qingliang Ou and Boxin Zhang and Jingqi Tang and Ziwei Yuan and Jianwei Dong and Jiaheng Dai and Dongdong Kuang and Zhangchi Feng and Qianrui Yang and Shaoyuan Chen and Jiahao Wang and Yaochen Han and Yuening Zhu and Jiaqi Liao and Xianglin Chen and Zhiyuan Ai and Yongwei Wu and Mingxing Zhang},
      year={2026},
      eprint={2612.13730v2},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2612.13730v2},
}
```

PDF 的 SHA-256 见 [SHA256SUMS](SHA256SUMS)，论文版本记录见 [CHANGELOG.md](CHANGELOG.md)。
