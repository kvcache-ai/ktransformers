# KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning

[中文](README_ZH.md) · [arXiv:2612.13730](https://arxiv.org/abs/2612.13730) · [arXiv PDF](https://arxiv.org/pdf/2612.13730) · [Fine-tuning cookbook](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/SFT/KTransformers-Fine-Tuning_Cookbook.md) · [Citation](#citation)

Peilin Li, Xingxing Hao, Hongbo Kang, Hongtao Chen, Weiyu Xie, Yujie Yang, Bowen Wu, Yaowei Zheng, Huanming Shen, Qingliang Ou, Boxin Zhang, Jingqi Tang, Ziwei Yuan, Jianwei Dong, Jiaheng Dai, Dongdong Kuang, Zhangchi Feng, Qianrui Yang, Shaoyuan Chen, Jiahao Wang, Yaochen Han, Yuening Zhu, Jiaqi Liao, Xianglin Chen, Zhiyuan Ai, Yongwei Wu, and Mingxing Zhang.

Corresponding author: Mingxing Zhang.

The [PDF in this repository](ktransformers-finetune.pdf) and citation match arXiv v2 (December 12, 2026). The summary and figures below refer to the October 10 [GitHub preprint, paper-ktft-v1.1](https://raw.githubusercontent.com/kvcache-ai/ktransformers/paper-ktft-v1.1/papers/kt-ft/ktransformers-finetune.pdf).

KTransformers-FineTune (KT-FT) lowers GPU memory requirements and improves training efficiency for local fine-tuning of large MoE models. Sparse expert activation reduces computation, but offloading still transfers large expert weights over PCIe. KT-FT brings computation to the data: the CPU executes routed experts while the GPU executes attention. A conventional PyTorch+OneDNN implementation of this co-computation paradigm has insufficient CPU efficiency at longer contexts. KT-FT addresses this bottleneck through layouts optimized across devices and execution stages, together with dynamic scheduling that handles uneven expert workloads.

In the paper's evaluation, KT-FT achieves **2.5–21.2× the throughput** of the compared offloading systems and supports contexts up to **128K tokens**. With the host CPU and sufficient system memory, it enables **BF16 LoRA fine-tuning of a 671B DeepSeek model at a 2K context length using 16GB of GPU memory**.

LoRA Experts use residual GPU memory for a shared adaptation path, accelerating convergence and improving final model quality through system-algorithm co-design. Through collaboration with LlamaFactory, these capabilities fit established workflows: LlamaFactory handles data processing and training orchestration, while KT-FT provides heterogeneous execution, enabling local customization on private data.

## Paper figures

![Offloading and CPU-GPU co-computation paradigms](assets/offload-vs-co-compute.png)

*Figure 1. Offloading and CPU-GPU co-computation for MoE fine-tuning.*

![End-to-end fine-tuning throughput](assets/end-to-end-throughput.png)

*Figure 8. End-to-end fine-tuning throughput from the paper.*

## Citation

[Download CITATION.bib](CITATION.bib) · [Export BibTeX from arXiv](https://arxiv.org/bibtex/2612.13730)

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

The PDF SHA-256 is recorded in [SHA256SUMS](SHA256SUMS). See [CHANGELOG.md](CHANGELOG.md) for paper versions.
