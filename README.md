# KGCNMP: Knowledge Graph Completion using Graph Convolutional Networks for Multi-Relational Prediction

### Overview

![KGCNMPFramework](KGCNMPFramework.jpg)

We integrate multiple relations from knowledge bases to construct a biological Knowledge Graph (KG) and develop an end-to-end knowledge graph completion model, named KGCNMP. 

KGCNMP introduces a Relational Graph Convolutional Network (RGCN) based encoder along with interaction-based decoders (ComplEx and DistMult) to accurately learn embeddings of entities and relations. Perceiving related knowledge, the model is capable of learning the connotation of different relations and endows biological entities and relations with more comprehensive and precise representations, which is beneficial to multi-relational downstream analyses. 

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

The current hyperparameter default is the same setting we use in this paper (for all ten folds).

To run the KDGene model, several parameters can be adjusted according to your specific needs. Below is a list of these parameters along with their descriptions: 

- `--model`: (str) Choice of decoder: `complex` or `distmult`. Default is `complex`.
- `--dim`: (int) Embedding dimension. 
- `--batch_size`: (int) Size of the batch used in training.
- `--learning_rate`: (float) Learning rate used for optimization. 
- `--epochs`: (int) Number of training epochs.
- `--runs`: (int) Number of independent runs.

Here is an example command to run the KGCNMP model with specified parameters: 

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

We select curated disease-gene associations from the DisGeNet database [1] as a benchmark dataset and apply the 10-fold cross-validation to evaluate the disease gene prediction algorithms. For each fold, there are 117,738 disease-gene associations in the training set and 13,082 in the testing set.  The dataset can be accessed at the following path: `/KDGene/DisGeNet_cv`.

To learn more comprehensive representations of diseases and genes, we introduce the knowledge of different relation types to construct a biological KG. Regarding diseases, the Disease-Symptom relations from SymMap [2] and the Drug-Disease relations from SIDER [3] are introduced into the KG. Regarding genes, we introduce the Protein-Protein Interactions (PPI) from STRING [4], the Drug-Protein relations from STITCH [5], the Protein-GO relations from GO [6], and the Protein-Pathway relations from KEGG [7]. All triples in the knowledge graph can be accessed at the path: `/KDGene/src_data`. **When opting to incorporate various types of relations into the knowledge graph**, it's essential to update the corresponding section within the code. Specifically, this adjustment needs to be made at line 66 in the datasets.py file.

In our framework, there are no restrictions on the entity type and relation type which means the construction of the KG is flexible. When you use it, the disease-gene relation facts can be added or subtracted from the KG to complete the training according to the demand. As the amount of knowledge in biomedical databases grows, abundant facts about new types of relations can be continuously added to the KG. **It is important to note** that when incorporating additional data, it is necessary to update the lists of entity and relation IDs. These lists can be found and updated in the file located at `/KDGene/DisGeNet_cv/ent_id (or rel_id)`.

### Reference

[1] Pang H, Wei S, Zhao Y, He L, Wang J, Liu B, et al. Effective attention-based network for syndrome differentiation of AIDS[J]. BMC Med Inform Decis Mak. 2020, 20(1): 264.

[2] Zhang B, Zhou L, Chen K, Fang X, Li Q, Gao Z, et al. Investigation on Phenomics of Traditional Chinese Medicine from the Diabetes[J]. Phenomics. 2024, 4(3): 257-68.

[3] Yuan C, Zhang W, Wang J, Huang C, Shu B, Liang Q, et al. Chinese Medicine Phenomics (Chinmedphenomics): Personalized, Precise and Promising[J]. Phenomics. 2022, 2(6): 383-8.

[4] Edgar R, Domrachev M, Lash AE. Gene Expression Omnibus: NCBI gene expression and hybridization array data repository[J]. Nucleic acids research. 2002, 30(1): 207-10.

[5] Weinstein JN, Collisson EA, Mills GB, Shaw KR, Ozenberger BA, Ellrott K, et al. The Cancer Genome Atlas Pan-Cancer analysis project[J]. Nat Genet. 2013, 45(10): 1113-20.

[6] Xu HY, Zhang YQ, Liu ZM, Chen T, Lv CY, Tang SH, et al. ETCM: an encyclopaedia of traditional Chinese medicine[J]. Nucleic acids research. 2019, 47(D1): D976-d82.

[7] Ru J, Li P, Wang J, Zhou W, Li B, Huang C, et al. TCMSP: a database of systems pharmacology for drug discovery from herbal medicines[J]. J Cheminform. 2014, 6: 13.