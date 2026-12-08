# Lumina-DiMOO 推理加速

以下命令在仓库根目录运行。将示例中的模型权重路径替换为实际路径。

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
