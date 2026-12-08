# Lumina-DiMOO 推理加速

## 克隆推理所需文件

A、B 的 `--prompt` 单图推理使用 `acceleration/`、`model/`、`generators/`、`utils/` 和 `config.py`。下面的稀疏克隆还保留依赖清单 `requirements.txt`、许可证和 README。

```bash
git clone --depth 1 --filter=blob:none --no-checkout --branch main \
  https://github.com/propellanesjc/Lumina-DiMOO-genai-project.git
cd Lumina-DiMOO-genai-project
git config core.sparseCheckout true
git config core.sparseCheckoutCone false
mkdir -p .git/info
printf '%s\n' \
  '/.gitignore' '/LICENSE' '/README.md' '/config.py' '/requirements.txt' \
  '/acceleration/' '/model/' '/generators/' '/utils/' > .git/info/sparse-checkout
git read-tree -mu HEAD
```

单图推理可以省略以下部分。

- `assets/`、`examples/` 和 `Technical-Report.pdf` 用于展示、示例和技术报告。
- `inference/` 是上游原版推理入口。运行官方基线时再检出。
- `train/`、`ht_grpo/`、`configs/`、`pre_tokenizer/`、`xllmx/`、`data/` 和 `VLMEvalKit/` 属于上游训练、数据及评测配套。B 的 200 条评测另需对应的 prompt 清单和历史对照数据。

运行以下命令时，将 `--checkpoint` 指向包含 tokenizer 和 VQ-VAE 的 Lumina-DiMOO 权重目录。方案 B 的 `--shortcut` 指向 DiMOO-Shortcut 权重文件。

## 方案 A · 对角线探针刷新

- 运行入口 [`acceleration/method_a/run.py`](acceleration/method_a/run.py)
- 缓存实现 [`acceleration/method_a/cache_forward.py`](acceleration/method_a/cache_forward.py)

```bash
python acceleration/method_a/run.py \
  --checkpoint /path/to/Lumina-DiMOO \
  --prompt 'Three blue chairs by a brick wall'
```

## 方案 B · Shortcut 复核＋精确重建

- 运行入口 [`acceleration/method_b/run.py`](acceleration/method_b/run.py)
- 复核与重建 [`acceleration/method_b/generator.py`](acceleration/method_b/generator.py)
- Shortcut 模型 [`acceleration/method_b/shortcut.py`](acceleration/method_b/shortcut.py)

```bash
python acceleration/method_b/run.py \
  --checkpoint /path/to/Lumina-DiMOO \
  --shortcut /path/to/dimoo-shortcut.pth \
  --prompt 'Three blue chairs by a brick wall'
```
