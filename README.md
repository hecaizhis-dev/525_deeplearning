# 金融文本情感分类（FinBERT）

cds525课程作业项目：用 **FinBERT** 做金融文本情绪三分类（negative / neutral / positive），并跑 loss / 学习率 / batch 的对比实验并出图。

---

## 项目结构

```text
525_deeplearning/
├── src/
│   ├── main.py              # 实验入口：Figure 1～6 与结果导出
│   ├── best_results.py      # 扫参后最佳超参：单跑一遍曲线与混淆矩阵等
│   ├── data_preprocessing.py # 数据集与 tokenizer
│   ├── training.py          # 划分数据、训练与评估
│   └── visualization.py     # 曲线图与预测对比表
├── data/dataset/
│   └── all-data.csv         # 情感标签 + 文本
└── output/
    ├── graphs/              # 运行后生成的图片
    └── csv/                 # 运行后生成的对比结果 CSV
```

---

## 安装

```text
pip install -r requirements.txt
```

---

## 数据说明

- 默认读取路径：`data/dataset/all-data.csv`
- 列含义：第一列为情感（如 `negative` / `neutral` / `positive`），第二列为文本；编码在代码中使用 `latin-1` 读取。

---

## 如何运行

```bash
cd D:\cursor\525_deeplearning
set PYTHONPATH=src
python src\main.py
```

---

## 实验与产出说明

- **Figure 1**：基准曲线（train loss / train acc / test acc）
- **Figure 2**：更换 loss 的对比
- **Figure 3–4**：学习率敏感性（loss、acc）
- **Figure 5–6**：batch size 敏感性（loss、acc）
- **表格/CSV**：测试集前 100 条预测对比

生成文件默认在：

- `output/graphs/`
- `output/csv/`

---

## 致谢 / 引用

- **模型**：`ProsusAI/finbert`
- **数据**：Financial PhraseBank（见 `data/dataset/FinancialPhraseBank/`）
