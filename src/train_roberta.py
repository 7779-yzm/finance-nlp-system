"""双任务中文预训练模型训练脚本（生产模型）。

共享 RoBERTa-wwm-ext 编码器，两个分类头分别输出 9 条业务条线与 3 档风险等级；
风险头使用类别加权交叉熵，优先保障“重大投诉”召回。

依赖（未安装时本脚本会自动提示，不影响轻量链路运行）：
    pip install torch transformers

用法：
    python -m src.train_roberta --epochs 3 --batch-size 32
    python -m src.quantize          # 动态量化并测速
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import MODEL_DIR, PROCESSED_DIR, REPORT_DIR, line_ids, write_json
from .features import RiskFeaturizer
from .metrics import classification_metrics

RISK_LABELS = [0, 1, 2]


def load_split(name: str) -> tuple[list[str], list[str], list[int]]:
    texts, lines, risks = [], [], []
    with open(PROCESSED_DIR / f"{name}.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            texts.append(rec["text"])
            lines.append(rec["line_id"])
            risks.append(int(rec["risk_level"]))
    return texts, lines, risks


class ComplaintDataset:
    def __init__(self, texts, line_labels, risk_labels, tokenizer, max_len: int):
        import numpy as np

        self.enc = tokenizer(texts, truncation=True, max_length=max_len, padding="max_length")
        line2id = {x: i for i, x in enumerate(line_ids())}
        self.line = np.array([line2id[x] for x in line_labels], dtype="int64")
        self.risk = np.array(risk_labels, dtype="int64")
        featurizer = RiskFeaturizer()
        self.keyword = featurizer.transform(texts).toarray().astype("float32")

    def __len__(self):
        return len(self.risk)

    def __getitem__(self, idx):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "keyword": self.keyword[idx],
            "line": int(self.line[idx]),
            "risk": int(self.risk[idx]),
        }


def build_model(keyword_dim: int):
    import torch
    from transformers import AutoModel

    class DualHeadRoberta(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained("hfl/chinese-roberta-wwm-ext")
            hidden = self.encoder.config.hidden_size
            self.keyword_proj = torch.nn.Linear(keyword_dim, hidden)
            self.dropout = torch.nn.Dropout(0.1)
            self.line_head = torch.nn.Linear(hidden, 9)
            self.risk_head = torch.nn.Linear(hidden, 3)

        def forward(self, input_ids, attention_mask, keyword):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = out.last_hidden_state[:, 0]
            fused = torch.tanh(pooled + self.keyword_proj(keyword))
            fused = self.dropout(fused)
            return self.line_head(fused), self.risk_head(fused)

    return DualHeadRoberta()


def evaluate_model(model, loader):
    import numpy as np
    import torch

    model.eval()
    line_pred, risk_pred, line_gold, risk_gold = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            line_logits, risk_logits = model(batch["input_ids"], batch["attention_mask"], batch["keyword"])
            line_pred.extend(np.argmax(line_logits.numpy(), axis=1).tolist())
            risk_pred.extend(np.argmax(risk_logits.numpy(), axis=1).tolist())
            line_gold.extend(batch["line"].numpy().tolist())
            risk_gold.extend(batch["risk"].numpy().tolist())
    id2line = {i: x for i, x in enumerate(line_ids())}
    return {
        "line": classification_metrics([id2line[x] for x in line_gold],
                                       [id2line[x] for x in line_pred], line_ids()),
        "risk": classification_metrics(risk_gold, risk_pred, RISK_LABELS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RoBERTa-wwm-ext 双任务训练")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--output", default=str(MODEL_DIR / "roberta_dual"))
    args = parser.parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - 可选依赖
        raise SystemExit("请先安装训练依赖：pip install torch transformers") from exc

    torch.manual_seed(20230930)
    tokenizer = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext")
    train_texts, train_lines, train_risks = load_split("train")
    val_texts, val_lines, val_risks = load_split("val")
    test_texts, test_lines, test_risks = load_split("test")

    train_ds = ComplaintDataset(train_texts, train_lines, train_risks, tokenizer, args.max_len)
    val_ds = ComplaintDataset(val_texts, val_lines, val_risks, tokenizer, args.max_len)
    test_ds = ComplaintDataset(test_texts, test_lines, test_risks, tokenizer, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = build_model(train_ds.keyword.shape[1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    risk_weight = torch.tensor([1.0, 1.5, 4.0], dtype=torch.float32, device=device)
    ce_line = torch.nn.CrossEntropyLoss()
    ce_risk = torch.nn.CrossEntropyLoss(weight=risk_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1,
                                                  total_iters=total_steps)

    best_val, best_state = -1.0, None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            keyword = batch["keyword"].to(device)
            line_logits, risk_logits = model(input_ids, attention_mask, keyword)
            loss = ce_line(line_logits, batch["line"].to(device)) + 1.2 * ce_risk(risk_logits, batch["risk"].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.item())
            if step % 200 == 0:
                print(f"[roberta] epoch {epoch} step {step}/{len(train_loader)} loss {running / step:.4f}")

        val_metrics = evaluate_model(model, val_loader)
        score = val_metrics["line"]["macro_f1"] + val_metrics["risk"]["macro_f1"]
        print(f"[roberta] epoch {epoch} val 条线F1 {val_metrics['line']['macro_f1']:.4f} "
              f"风险F1 {val_metrics['risk']['macro_f1']:.4f} 用时 {time.time() - t0:.0f}s")
        history.append({"epoch": epoch, "val": val_metrics})
        if score > best_val:
            best_val = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    torch.save({"state_dict": best_state, "keyword_dim": int(train_ds.keyword.shape[1])},
               out_dir / "dual_head.pt")

    test_metrics = evaluate_model(model, test_loader)
    write_json(REPORT_DIR / "roberta_metrics.json",
               {"test": test_metrics, "history": history,
                "config": {"epochs": args.epochs, "batch_size": args.batch_size,
                           "lr": args.lr, "max_len": args.max_len}})
    print(json.dumps({"test": {
        "line_macro_f1": test_metrics["line"]["macro_f1"],
        "risk_macro_f1": test_metrics["risk"]["macro_f1"],
        "major_recall": test_metrics["risk"]["per_class"]["2"]["recall"]}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
