import os
import re
import argparse
import numpy as np
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='', help='Data directory')
    parser.add_argument('--out_dir', type=str, default='', help='Output directory')
    parser.add_argument('--model', type=str, default='complex', choices=['complex', 'distmult'])
    parser.add_argument('--demo', action='store_true', help='Run in demo mode')
    return parser.parse_args()

args = parse_args()
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not args.data_dir: args.data_dir = os.path.join(current_dir, 'data')
if not args.out_dir: args.out_dir = os.path.join(args.data_dir, 'results')

def dis_drug_embeddings_fixed(embedding_file):
    embedding_dic = {}
    with open(embedding_file, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip("\n\r")
            if not line or line.startswith("#"): continue
            if "\t" in line:
                name, vec_part = line.split("\t", 1)
            else:
                parts = line.split(" ", 1)
                name, vec_part = parts[0], parts[1] if len(parts) > 1 else ""
            if vec_part:
                embedding_dic[name] = list(map(float, vec_part.split()))
    return embedding_dic

def score_function(h_emb, r_emb, t_emb, model_type):
    if model_type == 'complex':
        d = len(h_emb) // 2
        hr, hi = h_emb[:d], h_emb[d:]
        rr, ri = r_emb[:d], r_emb[d:]
        tr, ti = t_emb[:d], t_emb[d:]
        return np.sum(hr*rr*tr + hr*ri*ti + hi*rr*ti - hi*ri*tr)
    else:
        return np.sum(h_emb * r_emb * t_emb)

def HR_MRR_NDCG_at_k(truth_idx, ranked_list, k):
    hit, ndcg, mrr = 0, 0, 0
    if truth_idx in ranked_list[:k]:
        hit = 1
        rank = ranked_list.index(truth_idx)
        mrr = 1 / (rank + 1)
        ndcg = 1 / np.log2(rank + 2)
    return hit, ndcg, mrr

def evaluate_fixed_negatives(df_test, entity_emb, rel_emb, topks=[1, 3, 5, 10]):
    results, relation_results = [], {}
    grouped = df_test[df_test['label'] == 1].groupby(['head', 'relation'])
    for (h, r), group in grouped:
        if h not in entity_emb or r not in rel_emb: continue
        candidates_df = df_test[(df_test['head'] == h) & (df_test['relation'] == r)]
        h_emb, r_emb = np.array(entity_emb[h]), np.array(rel_emb[r])
        scores = []
        for _, row in candidates_df.iterrows():
            t_cand = str(row['tail'])
            if t_cand in entity_emb:
                scores.append((t_cand, score_function(h_emb, r_emb, np.array(entity_emb[t_cand]), args.model), row['label']))
        ranked = [cand for cand, _, _ in sorted(scores, key=lambda x: x[1], reverse=True)]
        positive_tails = group['tail'].tolist()
        for true_t in positive_tails:
            if true_t not in ranked: continue
            res = {'head': h, 'relation': r, 'tail': true_t}
            for k in topks:
                h_, n_, m_ = HR_MRR_NDCG_at_k(true_t, ranked, k)
                res[f'hit@{k}'], res[f'ndcg@{k}'], res[f'mrr@{k}'] = h_, n_, m_
            results.append(res)
            relation_results.setdefault(r, []).append(res)
    return results, relation_results

def evaluate_type_constrained(df_test, entity_emb, rel_emb, rel_map, type2entities, topks, hr_to_true_tails):
    rel_candidates_map = {}
    for rel in df_test['relation'].astype(str).unique():
        t_type = rel_map.get(rel, None)
        if t_type and t_type in type2entities:
            rel_candidates_map[rel] = [e for e in type2entities[t_type] if e in entity_emb]
        else:
            rel_candidates_map[rel] = list(entity_emb.keys())
    
    results, relation_results = [], {}
    for _, row in df_test[df_test['label'] == 1].iterrows():
        h, r, t = str(row['head']), str(row['relation']), str(row['tail'])
        if h not in entity_emb or t not in entity_emb or r not in rel_emb: continue
        h_emb, r_emb = np.array(entity_emb[h]), np.array(rel_emb[r])
        
        candidates = rel_candidates_map.get(r, list(entity_emb.keys()))
        if hr_to_true_tails:
            true_tails = hr_to_true_tails.get((h, r), set())
            candidates = [ct for ct in candidates if ct == t or ct not in true_tails]
            
        scores = []
        for ct in candidates:
            if ct in entity_emb:
                scores.append((ct, score_function(h_emb, r_emb, np.array(entity_emb[ct]), args.model)))
        ranked = [cand for cand, _ in sorted(scores, key=lambda x: x[1], reverse=True)]
        res = {'head': h, 'relation': r, 'tail': t, 'count': 1}
        for k in topks:
            h_, n_, m_ = HR_MRR_NDCG_at_k(t, ranked, k)
            res[f'hit@{k}'], res[f'ndcg@{k}'], res[f'mrr@{k}'] = h_, n_, m_
        results.append(res)
        relation_results.setdefault(r, []).append(res)
    return results, relation_results

def calc_rel_metrics(relation_results, topks):
    mets = {}
    for rel, res in relation_results.items():
        if res:
            df = pd.DataFrame(res)
            mets[rel] = {k: {'hit': df[f'hit@{k}'].mean(), 'count': len(res)} for k in topks}
    return mets

def build_hr_keys(dfs):
    hr_map = {}
    for df in dfs:
        if df.empty: continue
        df_pos = df[df['label'] == 1] if 'label' in df.columns else df
        for _, row in df_pos.iterrows():
            hr_map.setdefault((str(row['head']), str(row['relation'])), set()).add(str(row['tail']))
    return hr_map

def main():
    e_path = os.path.join(args.data_dir, "entity_type.xlsx")
    r_path = os.path.join(args.data_dir, "relation_type_map.xlsx")
    t2e, rmap = {}, {}
    if os.path.exists(e_path) and os.path.exists(r_path):
        et = pd.read_excel(e_path)
        for e, t in zip(et['entity'].astype(str), et['type']): t2e.setdefault(t, []).append(e)
        rt = pd.read_excel(r_path)
        rmap = dict(zip(rt['relation'].astype(str), rt['tail_type']))
        
    files = sorted([f for f in os.listdir(args.out_dir) if re.match(f'RGCN_standard_{args.model}_embeddings_(\d+).txt', f)])
    test_path = os.path.join(args.data_dir, "test_triples_multirel.xlsx")
    df_test = pd.read_excel(test_path)
    if args.demo: df_test = df_test.head(50)
    
    train_path, df_train = os.path.join(args.data_dir, "train_triples_multirel.xlsx"), pd.DataFrame()
    if os.path.exists(train_path):
        df_train = pd.read_excel(train_path)
        if args.demo: df_train = df_train.head(50)
        
    hr_map = build_hr_keys([df_train, df_test])
    
    for _, f in enumerate(files):
        e_emb = dis_drug_embeddings_fixed(os.path.join(args.out_dir, f))
        r_emb_f = os.path.join(args.out_dir, f"RGCN_standard_{args.model}_relation_embeddings_{re.search(r'_(\d+)\.txt', f).group(1)}.txt")
        if not os.path.exists(r_emb_f): continue
        r_emb = dis_drug_embeddings_fixed(r_emb_f)
        
        results_A, rel_A = evaluate_fixed_negatives(df_test, e_emb, r_emb)
        if t2e and rmap:
            results_B, rel_B = evaluate_type_constrained(df_test, e_emb, r_emb, rmap, t2e, [1,3,5,10], hr_map)
            print("Evaluated strategy B successfully.")

if __name__ == "__main__":
    main()
