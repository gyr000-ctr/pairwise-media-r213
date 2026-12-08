# softmaxnum

## 题面（可直接粘贴）

输入里出现 1000 时输出全是 NaN；调温度后顺序被打乱；只给概率却拿不到对数配分，调用方只能再算一遍。目标：与参照误差不超过 1e-12 且全部有限；温度缩放不改变最大项位置；最后一次调用返回的对数配分与参照一致（误差不超过 1e-12）；元素访问次数不超过长度的 5 倍。四项须同时成立。验收：cd softmaxnum && python -m pytest tests -q

## 运行方式

```
cd softmaxnum && python -m pytest tests -q
```
