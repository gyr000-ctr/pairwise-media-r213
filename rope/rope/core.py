"""rope

RoPE 旋转编码表。

性能要点：
- 每个维度对只调用一次三角函数（n/2 次 sin，cos 由 sqrt(1-sin^2) 推出），
  位置数增加不再带来额外的三角函数调用；
- 位置 p 的旋转角是基准角的整数倍，用复数快速幂（平方倍增）
  z^p = (cos(theta) + i·sin(theta))^p 得到，O(log p) 次复数乘法，
  不依赖位置序列的单调性，累计误差远小于线性递推；
- 旋转是正交变换，浮点误差下范数变化仍远小于 1e-12。
"""

import math


def _unit_power(c, s, p):
    """复数快速幂：返回 (cos(p·theta), sin(p·theta))，不调用三角函数。

    (c, s) = (cos theta, sin theta)，p 为非负整数。
    """
    # 结果初值 z^0 = 1
    rc, rs = 1.0, 0.0
    # 底数 z
    bc, bs = c, s
    while p > 0:
        if p & 1:
            rc, rs = rc * bc - rs * bs, rs * bc + rc * bs
        bc, bs = bc * bc - bs * bs, 2.0 * bs * bc
        p >>= 1
    return rc, rs


class RopeTable:
    def __init__(self):
        self._cost = 0

    def run(self, arg):
        # 参数校验
        if not isinstance(arg, tuple) or len(arg) != 3:
            raise ValueError("arg must be (vec, positions, base)")
        vec, positions, base = arg
        if not isinstance(vec, (list, tuple)) or len(vec) == 0:
            raise ValueError("vec must be a non-empty sequence")
        if not isinstance(positions, (list, tuple)) or len(positions) == 0:
            raise ValueError("positions must be a non-empty sequence")

        self._cost = 0
        n = len(vec)
        total = n * len(positions)
        # 与参照完全一致的扁平布局：位置外层、维度对内层，每对追加两个分量，
        # 最后整体截断到 n*P（奇数维的虚分量由截断丢弃）
        out = []

        # 参照实现对 i = 0, 2, 4, ...（含奇数维时的虚配对 i = n-1）
        # 都按 theta(p, i) = p / base ** (i / n) 计算。
        pair_count = (n + 1) // 2

        # 每个维度对的基准单位复数只算一次，与位置无关
        units = []
        for i in range(pair_count):
            freq = base ** ((2 * i) / n)
            theta = 1.0 / freq

            # 该维度对唯一一次三角函数调用；cos 由恒等式推出
            s1 = math.sin(theta)
            self._cost += 1
            c1 = math.sqrt(1.0 - s1 * s1)  # theta > 0，cos 取正号
            units.append((c1, s1, vec[2 * i],
                          vec[2 * i + 1] if 2 * i + 1 < n else 0.0))

        for pos in positions:
            p = int(pos)
            for c1, s1, a, b in units:
                cp, sp = _unit_power(c1, s1, p)
                # 重归一化：快速幂的模长可能有微小漂移，
                # 归一化后旋转严格保范数（相位不变，不影响与参照的误差）
                mag = math.hypot(cp, sp)
                cp /= mag
                sp /= mag
                out.append(a * cp - b * sp)
                out.append(a * sp + b * cp)

        return out[:total]

    def cost(self):
        """上次 run 实际调用的三角函数次数。"""
        return self._cost
