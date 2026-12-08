# layernorm

## 题面（可直接粘贴）

同一向量归一化后均值不是 0、方差不是 1；加入 eps 后小方差向量直接变成 0。目标：与参照误差不超过 1e-12；归一化后均值为 0、方差为 1（误差不超过 1e-9）；元素访问次数不超过长度的 5 倍。三项须同时成立。验收：cd layernorm && python -m pytest tests -q

## 运行方式

```
cd layernorm && python -m pytest tests -q
```
