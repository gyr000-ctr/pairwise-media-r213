# winattn

## 题面（可直接粘贴）

窗口注意力越界访问，左边界外仍分到权重，整行权重和大于 1，且窗口变大后结果不变。目标：与参照（因果 + 窗口）误差不超过 1e-12；每行权重和为 1（误差不超过 1e-12）；打分运算次数不超过行数乘行数乘窗口的 2 倍。三项须同时成立。验收：cd winattn && python -m pytest tests -q

## 运行方式

```
cd winattn && python -m pytest tests -q
```
