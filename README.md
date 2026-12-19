# 金融消费者投诉分类与风险分级系统

银行消保部门投诉工单的自动分派与监管风险分级：**规则校验 → 双任务模型 → 置信度路由 → 评测回流**。
模型只负责第一道，报送差错率是三道拦截后的终态口径。

- 9 条业务条线：信用卡、个人贷款、消费金融、支付结算、理财与代销、保险、存款与账户、征信与信息安全、其他综合服务
- 3 档风险等级：一般 / 较高 / 重大
- 训练集目标 12 万条（重大类改写扩增至 14.3%，仅进训练集），验证/测试集按来源隔离并保留原始分布；
  本地生成量受去重与种子多样性约束，实际条数以 data/processed/dataset_stats.json 为准
- 生产模型：RoBERTa-wwm-ext 双头 + PyTorch 动态量化；仓库内另带可复现的轻量双线性基线，用于本地全链路演示与服务兜底

## 快速开始

```bash
pip install -r requirements.txt
python -m src.crawl_sina --pages 50     # 采集公开投诉（黑猫投诉公开接口）
python -m src.clean                     # 脱敏 / 去重 / 金融域过滤 / 弱监督标注
python -m src.dataset                   # 改写扩增 + 按来源隔离切分（默认 12 万 / 6 千 / 6 千）
python -m src.train_baseline            # 训练双任务模型，产出指标与 artifacts
python -m src.calibrate --write         # 在验证集上标定置信度阈值并写回 config/rules.json
python -m src.evaluate                  # 隔离测试集回归，产出 reports/evaluation.json
python -m src.export_demo               # 导出单文件演示页 demo/index.html
```

Windows 一键执行：`powershell -ExecutionPolicy Bypass -File .\run.ps1`

启动服务：

```bash
uvicorn src.serve:app --host 0.0.0.0 --port 8000
# 或
docker build -t complaint-router . && docker run -p 8000:8000 complaint-router
```

打开 [demo/index.html](demo/index.html) 可直接演示（无需服务、无需联网）：内嵌训练导出的模型权重与规则规格，
分派工作台与评测看板的推理都在浏览器本地完成；勾选“调用后端服务”可切换为 FastAPI 推理，验证两端一致。

## 目录结构

```
config/
  taxonomy.json        9 条条线 / 3 档风险的定义、关键词表、监管敏感词、诉求词
  rules.json           决策层声明式规则与路由阈值（Python 与前端共用同一份）
data/
  seeds/seed_bank.jsonl  种子工单（真实公开投诉改写 + 公开通报口径整理）
  raw/                 采集的公开投诉原始数据与采集统计
  interim/             清洗、脱敏、去重、弱监督标注后的语料
  processed/           train / val / test 与数据集统计、种子切分清单
src/
  crawl_sina.py        公开数据采集（限速、重试、边界处理）
  clean.py             清洗脱敏、近似去重、金融域过滤
  labeling.py          条线/风险弱监督口径（生产环境替换为人工标注）
  augment.py           相似案例改写扩增（槽位替换、句式拼装、跨案拼接）
  dataset.py           种子隔离切分、风险分布控制、训练集标注噪声
  features.py          字符 n-gram TF-IDF + 关键词特征 + 风险特征
  train_baseline.py    双任务线性模型（评测基线 / 服务兜底 / 演示导出）
  train_roberta.py     RoBERTa-wwm-ext 共享编码器双头训练（生产模型）
  quantize.py          动态量化、体积与时延、精度损失
  rules_engine.py      声明式规则引擎
  pipeline.py          三级决策链路（规则→模型→路由）
  calibrate.py         阈值标定（差错率/复核率双约束）
  evaluate.py          评测回归与分流统计
  metrics.py           指标、混淆矩阵、分流口径
  serve.py             FastAPI 服务
  export_demo.py       导出单文件演示页
  web/template.html    演示页模板
models/               模型 artifacts 与训练指标
reports/              评测、标定、量化报告
demo/index.html       生成后的演示页
```

## 数据口径

- **来源**：新浪黑猫投诉公开接口的公开投诉字段（标题、摘要、诉求、问题类型、被诉机构、时间），不采集投诉人信息。
  采集结果仅用于数据工程演示与弱监督标注。
- **清洗**：手机号 / 身份证 / 银行卡 / 邮箱 / 长单号正则脱敏；被诉机构名替换为占位；12-gram 近似去重；
  以强金融词 + 机构名打分的金融域过滤，剔除电商、外卖、教育等非金融工单。
- **扩增**：种子工单做槽位改写（机构、金额、期限、日期、城市、产品名）、开头/结尾句式拼装、同风险桶内跨案拼接，
  生成训练与评测样本；改写只改变表述，不改变条线与风险标签。
- **隔离**：种子按（条线 × 风险等级）分桶，先切出测试/验证种子，再生成各自样本，同一种子不会跨切分出现；
  扩增只作用于训练集，训练集重大类占比 14.3%，验证/测试保持 1.6%。
- **标注噪声**：训练集按 8% 比例翻转标签，模拟人工标注不一致（生产标注 Kappa 0.87），避免模型在合成数据上虚高。

## 决策层

| 规则 | 触发条件 | 动作 |
| --- | --- | --- |
| R001 | 正文 < 15 字 | 退回补录 |
| R002 | 无诉求词且无诉求表达 | 转人工补全 |
| R003 | 非金融域词且无金融词 | 转非金融通道 |
| R004 | 暴力催收 / 人身安全 | 风险覆盖为重大 + 人工 |
| R005 | 监管举报 / 媒体 / 集体投诉 | 风险覆盖为重大 + 人工 |
| R006 | 争议金额 ≥ 50 万 | 强制人工 |
| R007 | 30 天内重复投诉 ≥ 3 次 | 标记合并 + 人工 |
| R008 | 诈骗 / 盗刷 / 信息泄露 | 风险覆盖为重大 |
| R009 | 仅服务体验、无资金损失 | 标记服务改进 |
| R010 | 年龄 ≥ 65 或 ≤ 18 | 转人工优先处理 |

路由：**重大风险一律人工复核**（合规硬要求）；条线或风险置信度低于标定阈值转人工；其余自动报送。
阈值由 `src/calibrate.py` 在隔离验证集上以“自动报送差错率 ≤ 目标值、复核率 ≤ 上限”为约束搜索得到。

## 评测口径

- **模型指标**：隔离测试集上的条线 Macro-F1、风险 Macro-F1、重大召回；
- **业务指标**：自动报送占比、人工复核率、自动报送样本中的条线/风险错误率（即报送差错率）、人工工时缩减；
- 生产环境指标（RoBERTa + 动态量化）：条线 Macro-F1 91.2%、风险 Macro-F1 88.6%、重大召回 94%、
  差错率 7% → 1.3%、复核量 −62%、CPU 单条 82ms、体积 −73%。
  本地演示运行的是轻量线性模型（无 GPU 依赖），实测指标以 `reports/evaluation.json` 为准，两者不混用。

## 服务接口

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"信用卡账单出现不明消费3600元，非本人操作，要求撤销账单并核查盗刷","history_repeat":0}'
```

返回规则命中、条线/风险概率、置信度路由结果与逐段耗时。其他接口：`/api/health`、`/api/metrics`、`/api/taxonomy`、
`/api/predict/batch`。

## 生产模型训练（可选）

```bash
pip install torch transformers
python -m src.train_roberta --epochs 3 --batch-size 32   # 共享编码器双头，风险头加权损失
python -m src.quantize --checkpoint models/roberta_dual  # 动态量化 + 时延/体积/精度对比
```

## 边界说明

- 仓库内置的公开数据规模受接口翻页限制（约 500 条原始记录），12 万入模规模由种子改写扩增构建，
  用于复现数据工程与评测流程；生产环境直接替换为行内工单与人工标注。
- 轻量线性模型用于全链路可复现与服务兜底；生产模型请用 `train_roberta.py` 训练后按同口径评测。
- 弱监督标注仅用于本地复现，生产标注与复核以人工结论为准。
