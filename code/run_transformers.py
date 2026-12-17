"""Fine-tune BERT-base-uncased and RoBERTa-base per target on the same 5 stratified
80/20 splits used in run_all.py. Resumable: finished (model, target, seed) runs in the
output CSV are skipped. Batches are length-bucketed with per-batch padding (max 128).
Usage: python run_transformers.py data.csv|data.xlsx out.csv [seeds e.g. 0,1,2,3,4]"""
import sys, os, re, numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
torch.set_num_threads(os.cpu_count()); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
d = pd.read_csv(sys.argv[1]) if sys.argv[1].endswith('.csv') else pd.read_excel(sys.argv[1]); out = sys.argv[2]
seeds = [int(s) for s in sys.argv[3].split(',')] if len(sys.argv) > 3 else range(5)
CFG = {'bert-base-uncased': ('BERT-base', 32), 'roberta-base': ('RoBERTa-base', 16)}  # batch sizes as in thesis
def maj(r):
    v, c = np.unique(r, return_counts=True); return int(v[c.argmax()]) if c.max() >= 2 else 0
X = np.array([re.sub(r'\s+', ' ', str(t).lower()).strip() for t in d.full_text])
res = pd.read_csv(out).to_dict('records') if os.path.exists(out) else []
done = {(r['model'], r['target'], r['seed']) for r in res}

def batches(lengths, bs, rng):
    idx = rng.permutation(len(lengths)); out = []
    for c in range(0, len(idx), bs * 20):               # sort within chunks of 20 batches
        chunk = sorted(idx[c:c + bs * 20], key=lambda i: lengths[i])
        out += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
    rng.shuffle(out); return out

for seed in seeds:
    for mname, (label, bs) in CFG.items():
        tok = AutoTokenizer.from_pretrained(mname)
        for p in ['PMLN', 'PPP', 'PTI']:
            if (label, p, seed) in done: continue
            y = np.array([maj(r) for r in d[[p + 'a1', p + 'a2', p + 'a3']].values])
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
            ids_tr = [tok(t, truncation=True, max_length=128)['input_ids'] for t in Xtr]
            ids_te = [tok(t, truncation=True, max_length=128)['input_ids'] for t in Xte]
            def collate(ids):
                L = max(map(len, ids)); pad = tok.pad_token_id
                inp = torch.tensor([i + [pad] * (L - len(i)) for i in ids])
                att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i in ids])
                return inp.to(dev), att.to(dev)
            torch.manual_seed(seed); rng = np.random.RandomState(seed)
            m = AutoModelForSequenceClassification.from_pretrained(mname, num_labels=3).to(dev)
            E = 3; steps = E * int(np.ceil(len(ytr) / bs))
            opt = torch.optim.AdamW(m.parameters(), lr=2e-5, eps=1e-8)
            sch = get_linear_schedule_with_warmup(opt, 0, steps); m.train()
            lens = [len(i) for i in ids_tr]
            for e in range(E):
                for b in batches(lens, bs, rng):
                    inp, att = collate([ids_tr[i] for i in b])
                    loss = m(input_ids=inp, attention_mask=att, labels=torch.tensor(ytr[b]).to(dev)).loss
                    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step(); sch.step(); opt.zero_grad()
            m.eval(); pr = np.zeros(len(yte), dtype=int); order = np.argsort([len(i) for i in ids_te])
            with torch.no_grad():
                for i in range(0, len(order), 64):
                    b = order[i:i + 64]; inp, att = collate([ids_te[j] for j in b])
                    pr[b] = m(input_ids=inp, attention_mask=att).logits.argmax(-1).cpu().numpy()
            P, R, F, _ = precision_recall_fscore_support(yte, pr, average='macro', zero_division=0)
            pc = f1_score(yte, pr, average=None, labels=[0, 1, 2], zero_division=0)
            res.append(dict(target=p, seed=seed, model=label, acc=accuracy_score(yte, pr), P=P, R=R, F1=F,
                            F1_neutral=pc[0], F1_favour=pc[1], F1_against=pc[2]))
            pd.DataFrame(res).to_csv(out, index=False)
            print(label, p, seed, 'acc=%.3f macroF1=%.3f' % (accuracy_score(yte, pr), F), flush=True)
