# geluact

## 题面（可直接粘贴）

激活函数在负半轴出现台阶，-1 附近输出抖动；大正值不再近似恒等。目标：与参照误差不超过 1e-12；零点输出为 0、大正值近似恒等（误差不超过 1e-6）；元素访问次数不超过长度的 3 倍。三项须同时成立。验收：cd geluact && python -m pytest tests -q

## 运行方式

```
cd geluact && python -m pytest tests -q
```
