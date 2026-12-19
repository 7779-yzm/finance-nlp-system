"""PyTorch 动态量化：体积、CPU 单条时延与精度损失对比。

在 RoBERTa 双任务模型训练完成后执行：
    python -m src.quantize --checkpoint models/roberta_dual
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel

from .config import MODEL_DIR, REPORT_DIR, write_json
from .train_roberta import ComplaintDataset, evaluate_model, load_split


class DualHeadRoberta(torch.nn.Module):
    def __init__(self, keyword_dim: int, encoder_dir: str | Path):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(encoder_dir))
        hidden = self.encoder.config.hidden_size
        self.keyword_proj = torch.nn.Linear(keyword_dim, hidden)
        self.dropout = torch.nn.Dropout(0.1)
        self.line_head = torch.nn.Linear(hidden, 9)
        self.risk_head = torch.nn.Linear(hidden, 3)

    def forward(self, input_ids, attention_mask, keyword):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0]
        fused = torch.tanh(pooled + self.keyword_proj(keyword))
        return self.line_head(fused), self.risk_head(fused)


def param_bytes(model) -> int:
    total = 0
    for tensor in model.state_dict().values():
        if tensor.dtype in (torch.qint8, torch.quint8):
            total += tensor.numel()
        elif tensor.dtype == torch.int64:
            total += tensor.numel() * 8
        else:
            total += tensor.numel() * 4
    return total


def benchmark(model, loader, rounds: int = 20) -> float:
    model.eval()
    batch = next(iter(loader))
    with torch.no_grad():
        model(batch["input_ids"], batch["attention_mask"], batch["keyword"])
        t0 = time.perf_counter()
        for _ in range(rounds):
            model(batch["input_ids"], batch["attention_mask"], batch["keyword"])
        elapsed = (time.perf_counter() - t0) / rounds
    return round(elapsed / max(1, len(batch["risk"])) * 1000, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="动态量化与部署指标")
    parser.add_argument("--checkpoint", default=str(MODEL_DIR / "roberta_dual"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=256)
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint)
    ckpt = torch.load(ckpt_dir / "dual_head.pt", map_location="cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = DualHeadRoberta(ckpt["keyword_dim"], ckpt_dir)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    test_texts, test_lines, test_risks = load_split("test")
    test_ds = ComplaintDataset(test_texts, test_lines, test_risks, tokenizer, args.max_len)
    loader = DataLoader(test_ds, batch_size=args.batch_size)

    print("[quantize] 评测原始模型 …")
    before = evaluate_model(model, loader)
    latency_before = benchmark(model, loader)
    size_before = param_bytes(model)

    quantized = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    quantized.eval()
    print("[quantize] 评测量化模型 …")
    after = evaluate_model(quantized, loader)
    latency_after = benchmark(quantized, loader)
    size_after = param_bytes(quantized)

    report = {
        "size_mb_before": round(size_before / 1024 / 1024, 2),
        "size_mb_after": round(size_after / 1024 / 1024, 2),
        "size_reduction": round(1 - size_after / size_before, 4),
        "latency_ms_before": latency_before,
        "latency_ms_after": latency_after,
        "line_macro_f1_before": before["line"]["macro_f1"],
        "line_macro_f1_after": after["line"]["macro_f1"],
        "risk_macro_f1_before": before["risk"]["macro_f1"],
        "risk_macro_f1_after": after["risk"]["macro_f1"],
        "major_recall_before": before["risk"]["per_class"]["2"]["recall"],
        "major_recall_after": after["risk"]["per_class"]["2"]["recall"],
        "line_drop_pp": round((before["line"]["macro_f1"] - after["line"]["macro_f1"]) * 100, 2),
        "risk_drop_pp": round((before["risk"]["macro_f1"] - after["risk"]["macro_f1"]) * 100, 2),
    }
    torch.save(quantized.state_dict(), ckpt_dir / "dual_head_quantized.pt")
    write_json(REPORT_DIR / "quantization.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
