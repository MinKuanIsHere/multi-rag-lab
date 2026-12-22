"""Reference list for the report. Every entry was checked online on 2026-12-21 (arXiv abstract pages, GitHub,
and Crossref DOI metadata for venues and pages); nothing here is from memory."""

REFERENCES = [
    {"key": "mmlongbench",
     "text": "Y. Ma, Y. Zang, L. Chen, M. Chen, Y. Jiao, X. Li, X. Lu, Z. Liu, Y. Ma, X. Dong, P. Zhang, L. Pan, "
             "Y.-G. Jiang, J. Wang, Y. Cao, and A. Sun, “MMLongBench-Doc: Benchmarking long-context document "
             "understanding with visualizations,” in <i>Advances in Neural Information Processing Systems 37 "
             "(NeurIPS 2024), Datasets and Benchmarks Track</i>, 2024, pp. 95963–96010. doi: 10.52202/079017-3041.",
     "url": "https://arxiv.org/abs/2407.01523"},
    {"key": "pixelrag",
     "text": "Y. Wang, Z. Li, Z. Wang, P. Teiletche, L. Jin, M. Zaharia, J. E. Gonzalez, and S. Min, “PIXELRAG: Web "
             "screenshots beat text for retrieval-augmented generation,” arXiv preprint arXiv:2606.28344, 2026.",
     "url": "https://arxiv.org/abs/2606.28344"},
    {"key": "rrf",
     "text": "G. V. Cormack, C. L. A. Clarke, and S. Buettcher, “Reciprocal rank fusion outperforms Condorcet and "
             "individual rank learning methods,” in <i>Proceedings of the 32nd International ACM SIGIR Conference on "
             "Research and Development in Information Retrieval</i>, 2009, pp. 758–759. doi: 10.1145/1571941.1572114.",
     "url": "https://doi.org/10.1145/1571941.1572114"},
    {"key": "bgem3",
     "text": "J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu, “M3-Embedding: Multi-linguality, "
             "multi-functionality, multi-granularity text embeddings through self-knowledge distillation,” in "
             "<i>Findings of the Association for Computational Linguistics: ACL 2024</i>, 2024, pp. 2318–2335. "
             "doi: 10.18653/v1/2024.findings-acl.137.",
     "url": "https://arxiv.org/abs/2402.03216"},
    {"key": "faiss",
     "text": "M. Douze, A. Guzhva, C. Deng, J. Johnson, G. Szilvasy, P.-E. Mazaré, M. Lomeli, L. Hosseini, and "
             "H. Jégou, “The Faiss library,” arXiv preprint arXiv:2401.08281, 2024.",
     "url": "https://arxiv.org/abs/2401.08281"},
    {"key": "vllm",
     "text": "W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, "
             "“Efficient memory management for large language model serving with PagedAttention,” in "
             "<i>Proceedings of the 29th Symposium on Operating Systems Principles (SOSP ’23)</i>, 2023, "
             "pp. 611–626. doi: 10.1145/3600006.3613165.",
     "url": "https://arxiv.org/abs/2309.06180"},
    {"key": "stvqa",
     "text": "A. F. Biten, R. Tito, A. Mafla, L. Gomez, M. Rusiñol, E. Valveny, C. V. Jawahar, and D. Karatzas, "
             "“Scene text visual question answering,” in <i>Proceedings of the IEEE/CVF International Conference on "
             "Computer Vision (ICCV)</i>, 2019, pp. 4290–4300. doi: 10.1109/ICCV.2019.00439.",
     "url": "https://arxiv.org/abs/1905.13648"},
    {"key": "litellm",
     "text": "BerriAI, “LiteLLM,” version 1.113.5 [Computer software], MIT License.",
     "url": "https://github.com/BerriAI/litellm"},
]

BIBTEX = """@misc{multiraglab2026,
  author       = {MinKuanIsHere},
  title        = {multi-rag-lab: Text, Image and Mixed Retrieval-Augmented Generation on Uploaded Documents --
                  A Personal Experiment},
  year         = {2026},
  howpublished = {\\url{https://github.com/MinKuanIsHere/multi-rag-lab}},
  note         = {Personal experiment report, not peer-reviewed}
}"""
