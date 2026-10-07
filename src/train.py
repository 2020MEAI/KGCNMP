import os
import random
import argparse
import torch
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv
import pandas as pd
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description="SyndromeKGNM RGCN Training Script")
    parser.add_argument('--data_dir', type=str, default='', help='Data directory')
    parser.add_argument('--out_dir', type=str, default='', help='Output directory')
    parser.add_argument('--model', type=str, default='complex', choices=['complex', 'distmult'])
    parser.add_argument('--dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_negatives', type=int, default=5)
    parser.add_argument('--margin', type=float, default=1.0)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--demo', action='store_true', help='Run in demo mode with a small dataset subset')
    return parser.parse_args()

args = parse_args()

current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not args.data_dir:
    args.data_dir = os.path.join(current_dir, 'data')
if not args.out_dir:
    args.out_dir = os.path.join(args.data_dir, 'results')

torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_triples(path, demo=False):
    xl = pd.ExcelFile(path)
    triples = []
    for sheet in xl.sheet_names:
        df = xl.parse(sheet)
        if demo:
            df = df.head(50)
        for _, row in df.iterrows():
            triples.append((str(row['head']), str(row['relation']), str(row['tail'])))
    return triples

def build_index_maps(triples):
    entities = sorted(set([h for h, _, _ in triples] + [t for _, _, t in triples]))
    relations = sorted(set([r for _, r, _ in triples]))
    ent2id = {e: i for i, e in enumerate(entities)}
    id2ent = {i: e for e, i in ent2id.items()}
    rel2id = {r: i for i, r in enumerate(relations)}
    id2rel = {i: r for r, i in rel2id.items()}
    return ent2id, id2ent, rel2id, id2rel

def build_edge_index_and_types(triples, ent2id, rel2id):
    edge_index = []
    edge_type = []
    for h, r, t in triples:
        edge_index.append((ent2id[h], ent2id[t]))
        edge_type.append(rel2id[r])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_type, dtype=torch.long)
    return edge_index, edge_type

class RGCN_Encoder(torch.nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, num_relations):
        super().__init__()
        self.conv1 = RGCNConv(in_dim, hid_dim, num_relations)
        self.conv2 = RGCNConv(hid_dim, out_dim, num_relations)
        self.dropout = torch.nn.Dropout(0.3)

    def forward(self, x, edge_index, edge_type):
        x = self.conv1(x, edge_index, edge_type)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index, edge_type)
        return x

class RGCN_Model(torch.nn.Module):
    def __init__(self, num_nodes, in_dim, hidden_dim, out_dim, num_relations, model_type='complex'):
        super().__init__()
        self.model_type = model_type
        self.x_embed = torch.nn.Embedding(num_nodes, in_dim)
        torch.nn.init.xavier_uniform_(self.x_embed.weight.data)
        self.encoder = RGCN_Encoder(in_dim, hidden_dim, out_dim, num_relations)
        self.rel_embed = torch.nn.Embedding(num_relations, out_dim)
        torch.nn.init.xavier_uniform_(self.rel_embed.weight.data)

    def forward(self, edge_index, edge_type):
        x = self.x_embed.weight
        x = self.encoder(x, edge_index, edge_type)
        return x

    def score_triples(self, h_idx, r_idx, t_idx, entity_emb=None):
        h = entity_emb[h_idx]
        r = self.rel_embed(r_idx)
        t = entity_emb[t_idx]
        if self.model_type == 'complex':
            d = h.size(-1) // 2
            hr, hi = h[..., :d], h[..., d:]
            rr, ri = r[..., :d], r[..., d:]
            tr, ti = t[..., :d], t[..., d:]
            return (hr * rr * tr + hr * ri * ti + hi * rr * ti - hi * ri * tr).sum(dim=-1)
        else: # distmult
            return torch.sum(h * r * t, dim=-1)

def sample_negative(triple_pos, num_nodes, pos_set, corrupt_head_prob=0.5):
    h, r, t = triple_pos
    negatives = []
    tries = 0
    while len(negatives) < 1 and tries < 50:
        if random.random() < corrupt_head_prob:
            h_neg = random.randrange(num_nodes)
            if (h_neg, r, t) not in pos_set:
                negatives.append((h_neg, r, t))
        else:
            t_neg = random.randrange(num_nodes)
            if (h, r, t_neg) not in pos_set:
                negatives.append((h, r, t_neg))
        tries += 1
    if len(negatives) == 0:
        if random.random() < corrupt_head_prob:
            negatives.append((random.randrange(num_nodes), r, t))
        else:
            negatives.append((h, r, random.randrange(num_nodes)))
    return negatives[0]

def generate_negative_batch(batch_pos, num_nodes, pos_set, num_negatives=1):
    negs = []
    for (h, r, t) in batch_pos:
        for _ in range(num_negatives):
            negs.append(sample_negative((h, r, t), num_nodes, pos_set))
    return negs

def save_embeddings(path, id2item, emb_tensor):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"{len(id2item)}\t{emb_tensor.size(1)}\n")
        for i in range(len(id2item)):
            name = id2item[i].strip()
            vec_str = ' '.join(f"{v:.8f}" for v in emb_tensor[i].tolist())
            f.write(f"{name}\t{vec_str}\n")

def train_and_save(triples, ent2id, id2ent, rel2id, id2rel, edge_index, edge_type, run_id=0):
    num_nodes = len(ent2id)
    num_rels = len(rel2id)
    triples_ids = [(ent2id[h], rel2id[r], ent2id[t]) for (h, r, t) in triples]
    pos_set = set(triples_ids)

    in_dim = 2 * args.dim if args.model == 'complex' else args.dim
    model = RGCN_Model(
        num_nodes=num_nodes,
        in_dim=in_dim,
        hidden_dim=in_dim,
        out_dim=in_dim,
        num_relations=num_rels,
        model_type=args.model
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    pos_triples_arr = np.array(triples_ids, dtype=np.int64)
    num_pos = len(pos_triples_arr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(num_pos)
        losses = []
        for start in range(0, num_pos, args.batch_size):
            end = min(start + args.batch_size, num_pos)
            batch_idx = perm[start:end]
            batch_pos = pos_triples_arr[batch_idx]

            neg_triples = generate_negative_batch(batch_pos.tolist(), num_nodes, pos_set, args.num_negatives)

            pos_h = torch.tensor(batch_pos[:, 0], dtype=torch.long, device=device)
            pos_r = torch.tensor(batch_pos[:, 1], dtype=torch.long, device=device)
            pos_t = torch.tensor(batch_pos[:, 2], dtype=torch.long, device=device)

            neg_arr = np.array(neg_triples, dtype=np.int64)
            neg_h = torch.tensor(neg_arr[:, 0], dtype=torch.long, device=device)
            neg_r = torch.tensor(neg_arr[:, 1], dtype=torch.long, device=device)
            neg_t = torch.tensor(neg_arr[:, 2], dtype=torch.long, device=device)

            entity_emb = model(edge_index.to(device), edge_type.to(device))

            score_pos = model.score_triples(pos_h, pos_r, pos_t, entity_emb=entity_emb)
            score_neg = model.score_triples(neg_h, neg_r, neg_t, entity_emb=entity_emb)

            score_pos_rep = score_pos.repeat_interleave(args.num_negatives)
            loss_batch = F.relu(args.margin - score_pos_rep + score_neg).mean()

            optimizer.zero_grad()
            loss_batch.backward()
            optimizer.step()
            losses.append(float(loss_batch.detach().cpu().item()))

        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"Epoch {epoch}/{args.epochs} avg_loss={np.mean(losses) if losses else 0.0:.6f}")

    os.makedirs(args.out_dir, exist_ok=True)
    model.eval()
    with torch.no_grad():
        final_entity_emb = model(edge_index.to(device), edge_type.to(device)).cpu()
        final_rel_emb = model.rel_embed.weight.data.cpu()

    ent_path = os.path.join(args.out_dir, f"RGCN_standard_{args.model}_embeddings_{run_id}.txt")
    rel_path = os.path.join(args.out_dir, f"RGCN_standard_{args.model}_relation_embeddings_{run_id}.txt")
    save_embeddings(ent_path, id2ent, final_entity_emb)
    save_embeddings(rel_path, id2rel, final_rel_emb)
    print(f"Saved entity embeddings to: {ent_path}")
    print(f"Saved relation embeddings to: {rel_path}")

def main():
    input_path = os.path.join(args.data_dir, "train_triples_multirel.xlsx")
    if not os.path.exists(input_path):
        print(f"Error: Training file not found at {input_path}")
        return
        
    triples = load_triples(input_path, demo=args.demo)
    if not triples:
        return
        
    ent2id, id2ent, rel2id, id2rel = build_index_maps(triples)
    edge_index, edge_type = build_edge_index_and_types(triples, ent2id, rel2id)

    for run in range(args.runs):
        print(f"\n===== START RUN {run} ({args.model}) =====")
        train_and_save(triples, ent2id, id2ent, rel2id, id2rel, edge_index, edge_type, run)

if __name__ == "__main__":
    main()
