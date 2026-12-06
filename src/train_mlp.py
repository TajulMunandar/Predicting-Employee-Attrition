"""Model 4: Tabular ResNet-MLP (PyTorch, CPU).

Numerics -> QuantileTransformer(output_distribution='normal') fit on the training fold
only; categoricals -> entity embeddings. BCEWithLogitsLoss, AdamW, per-step
CosineAnnealingLR, best epoch chosen on the validation fold.

Run with the venv interpreter (CPU torch lives there):
    .venv/Scripts/python.exe src/train_mlp.py
"""
import torch  # noqa: I001  -- must be imported before sklearn/lightgbm (Windows OpenMP DLL clash)
import torch.nn as nn

import copy

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

import config as C
from runner import FoldData, base_parser, run_cv


class ResBlock(nn.Module):
    def __init__(self, d: int, drop: float):
        super().__init__()
        self.f = nn.Sequential(
            nn.BatchNorm1d(d), nn.SiLU(), nn.Linear(d, d),
            nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d),
        )

    def forward(self, x):
        return x + self.f(x)


class TabResNet(nn.Module):
    def __init__(self, n_num: int, cards: list[int], d: int, n_blocks: int, drop: float):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(c + 1, min(16, (c + 1) // 2 + 1)) for c in cards)
        in_dim = n_num + sum(e.embedding_dim for e in self.embs)
        self.inp = nn.Linear(in_dim, d)
        self.blocks = nn.Sequential(*[ResBlock(d, drop) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, 1))

    def forward(self, x_num, x_cat):
        parts = [x_num] + [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        return self.head(self.blocks(self.inp(torch.cat(parts, dim=1)))).squeeze(1)


@torch.no_grad()
def predict(model, xn, xc, bs=65536):
    model.eval()
    out = [torch.sigmoid(model(xn[i:i + bs], xc[i:i + bs])) for i in range(0, len(xn), bs)]
    return torch.cat(out).numpy()


def main():
    p = base_parser("mlp")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.15)
    args = p.parse_args()
    torch.set_num_threads(C.N_JOBS)

    def fit_predict(fd: FoldData):
        torch.manual_seed(fd.seed)
        np.random.seed(fd.seed)
        cats = list(fd.cat_cols)
        nums = [c for c in fd.X_tr.columns if c not in cats]

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                 subsample=200_000, random_state=fd.seed)
        xn_tr = torch.from_numpy(qt.fit_transform(fd.X_tr[nums].to_numpy(np.float32)).astype(np.float32))
        xn_va = torch.from_numpy(qt.transform(fd.X_va[nums].to_numpy(np.float32)).astype(np.float32))
        xn_te = torch.from_numpy(qt.transform(fd.X_te[nums].to_numpy(np.float32)).astype(np.float32))
        # category codes are shared train/test (built on the union); +1 reserves 0 for unseen (-1)
        to_cat = lambda X: torch.from_numpy(np.stack([X[c].cat.codes.to_numpy() + 1 for c in cats], 1).astype(np.int64))
        xc_tr, xc_va, xc_te = to_cat(fd.X_tr), to_cat(fd.X_va), to_cat(fd.X_te)
        cards = [len(fd.X_tr[c].cat.categories) for c in cats]
        y_tr = torch.from_numpy(fd.y_tr.astype(np.float32))

        model = TabResNet(len(nums), cards, args.width, args.blocks, args.dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        epochs = 2 if fd.smoke else args.epochs
        steps = (len(y_tr) + args.bs - 1) // args.bs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
        loss_fn = nn.BCEWithLogitsLoss()

        best_auc, best_state, best_ep = -1.0, None, -1
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(y_tr))
            for i in range(steps):
                idx = perm[i * args.bs:(i + 1) * args.bs]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(xn_tr[idx], xc_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()
                sched.step()
            va_auc = roc_auc_score(fd.y_va, predict(model, xn_va, xc_va))
            if va_auc > best_auc:
                best_auc, best_state, best_ep = va_auc, copy.deepcopy(model.state_dict()), ep
        model.load_state_dict(best_state)
        return predict(model, xn_va, xc_va), predict(model, xn_te, xc_te), f"best_epoch={best_ep}"

    run_cv(args, fit_predict, f"{args.name} (w={args.width},b={args.blocks},ep={args.epochs})")


if __name__ == "__main__":
    main()
