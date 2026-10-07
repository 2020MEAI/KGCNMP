# SyndromeKGNM: A Framework for TCM Disease-Syndrome Biomarker Discovery via Knowledge Graph Completion and Network Medicine

### Overview

![SyndromeKGNM framework](SyndromeKGNMFramework.png)

SyndromeKGNM integrates traditional Chinese medicine and molecular data to construct disease-syndrome-centered knowledge graphs, predict syndrome-associated genes through knowledge graph completion, screen core disease-syndrome genes with network medicine, and perform multi-dimensional biological validation.

The knowledge graph completion component uses a Relational Graph Convolutional Network (RGCN) encoder with ComplEx and DistMult decoders to learn entity and relation embeddings for downstream network-medicine analyses.

### Requirements

Before you begin, ensure you have the following packages on your system:

- python = 3.7+
- torch >= 1.7
- torch_geometric
- numpy
- pandas
- tqdm

### Usage

```bash
python src/train.py
```

The default hyperparameters correspond to the settings used in this study.

The following parameters can be adjusted for a run:

- `--model`: (str) Choice of decoder: `complex` or `distmult`. Default is `complex`.
- `--dim`: (int) Embedding dimension. 
- `--batch_size`: (int) Size of the batch used in training.
- `--lr`: (float) Learning rate used for optimization.
- `--epochs`: (int) Number of training epochs.
- `--runs`: (int) Number of independent runs.

For example:

```bash
python src/train.py --dim 100 --model complex --batch_size 1024 --lr 0.01 --epochs 100
```

Adjust these parameters based on your dataset and the computational resources available to you.

#### Demo

Additionally, we provide a demo version of the pipeline for debugging purposes. This demo consists of an ultra-small sampled subset of training and testing sets. To use this demo dataset, append the `--demo` flag.

```bash
python src/train.py --model complex --demo
python eval/evaluate.py --model complex --demo
```

Please note, this function is intended solely for demonstration and code-testing purposes and should not be used for scientific evaluation.

#### Evaluation Process

After training, the embeddings are automatically saved to the `data/results` directory. We provide the scripts in `eval/` to calculate multiple evaluation metrics and validate our results. 

The main script is `evaluate.py`, which is designed to calculate multiple evaluation metrics, including HR@k, MRR, NDCG and top@1,3,5,10:

To run the evaluation:

```bash
python eval/evaluate.py --model complex
```

This evaluation script covers both fixed negatives sampling strategies and full type-constrained metrics. The evaluation results are saved in Excel formats within the `data/results` folder.

Additionally, to determine the Top 100 interacting genes matching external references and diseases, use the helper script:

```bash
python eval/get_inter_gene_Top100.py
```

### Dataset

The default knowledge graph data are stored in the repository's `data/` directory. The training and test triples are provided in `data/train_triples_multirel.xlsx` and `data/test_triples_multirel.xlsx`; entity and relation type maps are provided in `data/entity_type.xlsx` and `data/relation_type_map.xlsx`.

The entity and relation maps define the types used by type-constrained evaluation. The training script builds its entity and relation IDs from the training triples, so the maps and triples should be updated together when preparing a different graph.

### Reference

[1] Hu JQ, Wang CC, Duan F, Li XT, Liu R, Xu WM, et al. Study on macrocosmic diagnostic criteria for coronary heart disease with intermingled phlegm and blood stasis syndrome [in Chinese]. Zhongguo Zhong Xi Yi Jie He Za Zhi. 2016;36(10):1164–8.

[2] China Association of Chinese Medicine. Guideline for the diagnosis and treatment of stable angina pectoris of coronary heart disease in traditional Chinese medicine [in Chinese]. Zhongyi Zazhi. 2019;60(21):1880–90.

[3] Specialty Committee of Digestive System Diseases, Chinese Association of Integrative Medicine. Expert consensus on the diagnosis and treatment of nonalcoholic fatty liver disease with integrated traditional Chinese and Western medicine (2025) [in Chinese]. Zhongguo Zhong Xi Yi Jie He Xiao Hua Za Zhi. 2025;33(4):339–50.

[4] Gao TS, Ni Q. Guideline for the diagnosis and treatment of thyroid nodules by integrating disease and syndrome (2022) [in Chinese]. Zhongyi Zazhi. 2023;64(4):425–32.

[5] Wang Y. Expert consensus on the integrated traditional Chinese and Western medicine diagnosis and treatment of vascular Parkinsonism (2022) [in Chinese]. Chin J Stroke. 2022;17(4):334–40.

[6] Zhou X, Lei L, Liu J, Halu A, Zhang Y, Li B, et al. A systems approach to refine disease taxonomy by integrating phenotypic and molecular networks. EBioMedicine. 2018;31:79–91.

[7] Menche J, Sharma A, Kitsak M, Ghiassian SD, Vidal M, Loscalzo J, et al. Uncovering disease–disease relationships through the incomplete interactome. Science. 2015;347(6224):1257601.

[8] Guney E, Menche J, Vidal M, Barabási AL. Network-based in silico drug efficacy screening. Nat Commun. 2016;7:10331.

[9] Yang G, Zhou S, He H, Shen Z, Liu Y, Hu J, et al. Exploring the “gene-protein-metabolite” network of coronary heart disease with phlegm and blood stasis syndrome by integrated multi-omics strategy. Front Pharmacol. 2022;13:1022627.
