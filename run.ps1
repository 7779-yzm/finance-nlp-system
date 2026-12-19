# 一键复现：采集 → 清洗 → 构建 → 训练 → 标定 → 评测 → 导出演示
# 用法：powershell -ExecutionPolicy Bypass -File .\run.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path "data/raw/sina_raw.jsonl")) {
    Write-Host "[1/7] 采集公开投诉数据 …"
    python -m src.crawl_sina --pages 50
} else {
    Write-Host "[1/7] 已有原始数据，跳过采集"
}

Write-Host "[2/7] 清洗、脱敏、去重、弱监督标注 …"
python -m src.clean

Write-Host "[3/7] 构建训练 / 验证 / 测试集（含重大类改写扩增）…"
python -m src.dataset

Write-Host "[4/7] 训练双任务模型 …"
python -m src.train_baseline

Write-Host "[5/7] 阈值标定（写回 config/rules.json）…"
python -m src.calibrate --write

Write-Host "[6/7] 评测回归 …"
python -m src.evaluate

Write-Host "[7/7] 导出演示页 …"
python -m src.export_demo

Write-Host "完成。演示页：demo/index.html；服务：uvicorn src.serve:app --port 8000"
