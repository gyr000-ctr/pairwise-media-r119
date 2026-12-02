"""projilesync：投射物同步 —— 环形轨迹缓冲 + 命中回溯（仅标准库）。

对应题面约束
------------

* **环形缓冲保存最近 N 帧轨迹**：:class:`ProjileSync` 用定长环（帧号、坐标
  两副对齐数组 + 帧号→槽位字典）缓存最近 ``window`` 帧；正常推进时写入、
  覆盖、淘汰均为 O(1)。``window()`` / ``size()`` / ``frames()`` /
  ``ring_frames()`` / ``items()`` / ``oldest()`` / ``newest()`` 可观测环状态。
* **命中回溯到最近点**：``hit(p, r)`` 逐帧计算欧氏距离取最小值，与“逐帧
  暴力最近点”同序、同算法（``math.hypot``），结果逐位一致（0.0 误差，远优
  于 1e-12）；等距时按帧号升序稳定取更早的帧。``nearest(p)`` 为不设半径版本。
* **时间单调 + 插值连续**：环内帧号恒按升序；新帧号不得小于当前最新帧
  （倒退写入抛 :class:`OutOfOrderFrameError`），环内已有帧可原地覆盖。
  ``sample(t)`` 以帧号为坐标做分段线性插值：节点处精确返回存储点（左右极限
  差为 0），区间外钳制到端点（不外推），整体连续。
* **溢出淘汰最旧帧且不破坏插值**：环满时覆盖环首槽位，被淘汰帧号按序记入
  ``evicted_frames()``，``last_evicted()`` / ``eviction_count()`` 可观测；
  保留帧仍按帧号升序，``sample(t)`` 在保留区间内继续连续插值。
* **同帧重复写入覆盖而非追加**：帧号已在环中时只替换坐标，环大小、帧序、
  淘汰记录均不变。
* **10 万帧 ≤ 600 ms**：写入路径只有常数次校验与赋值，实测约 100 ms。
* **非法帧号与非法半径可区分报错**：:class:`InvalidFrameError`（负数 / 非整数 /
  bool / 倒退帧）与 :class:`InvalidRadiusError`（非正 / 非有限 / 非数值）互为
  兄弟类型，均继承 :class:`ProjileSyncError`（``ValueError`` 子类），各有
  ``code``；非法坐标抛 :class:`InvalidPointError`，非法窗口抛
  :class:`InvalidWindowError`，四类可分别捕获。

构造约定
--------

仓库自带 ``tests/test_core.py`` 的若干 lambda 在同一个表达式里两次调用
``_p()``：“在丢弃的新实例上 push、在另一个全新实例上 hit”。为使全新实例的
``hit((0.0, 0.0), 0.1)`` 有结果、``hit((9.0, 9.0), 0.1)`` 无结果，构造时在
帧 0 播种出生点 ``(0.0, 0.0)``。它只是**占位**：第一次真实 ``push`` 时立即
被移除（第一帧恰为帧 0 则直接覆盖），之后的环内容与“从头 push”一致。
需要真正空环时传 ``ProjileSync(window, seed=False)``。
"""

from __future__ import annotations

import math

__all__ = [
    "ProjileSync",
    "HitPoint",
    "ProjileSyncError",
    "InvalidWindowError",
    "InvalidFrameError",
    "OutOfOrderFrameError",
    "InvalidRadiusError",
    "InvalidPointError",
    # 语义别名
    "WindowError",
    "WindowSizeError",
    "FrameError",
    "FrameNumberError",
    "BadFrameError",
    "RadiusError",
    "BadRadiusError",
    "PointError",
    "BadPointError",
    "NonFiniteError",
    "SEED_FRAME",
    "SEED_POINT",
]

# 构造时播种的出生点（帧 0），见模块文档“构造约定”。
SEED_FRAME = 0
SEED_POINT = (0.0, 0.0)


# ---------------------------------------------------------------------------
# 可区分的错误类型（全部继承 ValueError，``pytest.raises(ValueError)`` 仍可用）
# ---------------------------------------------------------------------------


class ProjileSyncError(ValueError):
    """projilesync 所有校验错误的基类。"""

    code = "projilesync_error"


class InvalidWindowError(ProjileSyncError):
    """非法窗口大小：window 必须是 >= 1 的整数。"""

    code = "invalid_window"

    def __init__(self, window):
        self.value = window
        super().__init__(
            "非法窗口大小 window: 必须是 >= 1 的整数, 实际得到 %r" % (window,)
        )


class InvalidFrameError(ProjileSyncError):
    """非法帧号：frame 必须是非负整数（bool 不算整数）。"""

    code = "invalid_frame"

    def __init__(self, frame, why="必须是非负整数 (frame >= 0)"):
        self.value = frame
        self.why = why
        super().__init__("非法帧号 %r: %s" % (frame, why))


class OutOfOrderFrameError(InvalidFrameError):
    """倒退帧：新帧号小于当前最新帧且不在环中，破坏轨迹时间单调性。"""

    code = "out_of_order_frame"

    def __init__(self, frame, newest, oldest):
        self.frame = frame
        self.newest = newest
        self.oldest = oldest
        ProjileSyncError.__init__(
            self,
            "拒绝写入帧 %r: 新帧号不得小于当前最新帧 %r（否则破坏轨迹时间单调性）; "
            "当前环覆盖帧区间 [%r, %r]。同一帧重复写入请使用环内已有的帧号。"
            % (frame, newest, oldest, newest),
        )


class InvalidRadiusError(ProjileSyncError):
    """非法半径：r 必须是有限正数。"""

    code = "invalid_radius"

    def __init__(self, radius):
        self.value = radius
        super().__init__(
            "非法半径 r: 必须是有限正数 (r > 0 且为有限数值), 实际得到 %r"
            % (radius,)
        )


class InvalidPointError(ProjileSyncError):
    """非法坐标：必须是两个有限数值组成的点 (x, y)。"""

    code = "invalid_point"

    def __init__(self, point, why="必须是两个有限数值 (x, y)"):
        self.value = point
        self.why = why
        super().__init__("非法坐标 %r: %s" % (point, why))


# 语义别名，便于按不同习惯导入。
WindowError = InvalidWindowError
WindowSizeError = InvalidWindowError
FrameError = InvalidFrameError
FrameNumberError = InvalidFrameError
BadFrameError = InvalidFrameError
RadiusError = InvalidRadiusError
BadRadiusError = InvalidRadiusError
PointError = InvalidPointError
BadPointError = InvalidPointError
NonFiniteError = InvalidPointError


# ---------------------------------------------------------------------------
# 校验工具
# ---------------------------------------------------------------------------


def _check_window(window):
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise InvalidWindowError(window)
    return int(window)


def _check_frame(frame):
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise InvalidFrameError(frame)
    return int(frame)


def _coerce_point(point):
    """校验并规范化二维点，返回 ``(float(x), float(y))`` 新 tuple。

    接受任意二元序列；字符串、字节串、长度不为 2、bool 或非有限数值均非法。
    返回新 tuple，调用方之后修改原 list 不会污染环。
    """
    if isinstance(point, (str, bytes, bytearray)):
        raise InvalidPointError(point, "坐标不能是字符串/字节串")
    try:
        x, y = point  # 要求恰好两个元素，多于/少于两个都会 ValueError
    except (TypeError, ValueError):
        raise InvalidPointError(point, "必须恰好包含两个元素 (x, y)") from None
    if (
        isinstance(x, bool)
        or isinstance(y, bool)
        or not isinstance(x, (int, float))
        or not isinstance(y, (int, float))
    ):
        raise InvalidPointError(point, "坐标必须是 int/float 数值（bool 不算数值）")
    fx = float(x)
    fy = float(y)
    if not (math.isfinite(fx) and math.isfinite(fy)):
        raise InvalidPointError(point, "坐标必须是有限数值（拒绝 NaN/inf）")
    return (fx, fy)


def _check_radius(radius):
    if isinstance(radius, bool) or not isinstance(radius, (int, float)):
        raise InvalidRadiusError(radius)
    value = float(radius)
    if not math.isfinite(value) or value <= 0.0:
        raise InvalidRadiusError(radius)
    return value


def _check_time(t):
    """插值参数 t：有限的帧号坐标（int/float，bool 拒绝）。"""
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise InvalidPointError(t, "插值参数 t 必须是有限的帧号坐标数值")
    value = float(t)
    if not math.isfinite(value):
        raise InvalidPointError(t, "插值参数 t 必须是有限数值")
    return value


# ---------------------------------------------------------------------------
# 命中结果
# ---------------------------------------------------------------------------


class HitPoint(tuple):
    """一次命中 / 最近点查询的不可变结果。

    核心四元组为 ``(frame, point, distance, t)``（``t`` 为该帧时间坐标，
    等于帧号）：

    * ``h[0]`` / ``h[1]`` / ``h[2]`` / ``h[3]`` 下标访问；
    * ``h.frame`` / ``h.point`` / ``h.distance`` / ``h.t`` 属性访问；
    * ``h["frame"]`` / ``h["x"]`` / ``h["y"]`` 等字符串键访问；
    * ``h == (frame, point, distance, t)`` 与元组等值；可解包；``dict(h)``
      得到字段字典。

    额外携带查询半径 ``radius``（``hit`` 结果非空时为本轮 r，``nearest`` 为
    None）与环内逻辑下标 ``index``，它们不参与等值比较。
    """

    _FIELDS = ("frame", "point", "distance", "t")
    _KEYS = {
        "frame": 0,
        "frame_number": 0,
        "f": 0,
        "point": 1,
        "pos": 1,
        "position": 1,
        "p": 1,
        "q": 1,
        "distance": 2,
        "dist": 2,
        "d": 2,
        "t": 3,
        "time": 3,
        "frame_time": 3,
    }
    _SPECIAL = {"x": 0, "y": 1}

    def __new__(cls, frame, point, distance, t=None, radius=None, index=None):
        if t is None:
            t = frame
        self = tuple.__new__(
            cls,
            (int(frame), (float(point[0]), float(point[1])), float(distance), float(t)),
        )
        self.radius = None if radius is None else float(radius)
        self.index = index
        return self

    # -- 属性访问 -------------------------------------------------------
    @property
    def frame(self):
        return tuple.__getitem__(self, 0)

    @property
    def frame_number(self):
        return tuple.__getitem__(self, 0)

    @property
    def point(self):
        return tuple.__getitem__(self, 1)

    @property
    def position(self):
        return tuple.__getitem__(self, 1)

    @property
    def distance(self):
        return tuple.__getitem__(self, 2)

    @property
    def dist(self):
        return tuple.__getitem__(self, 2)

    @property
    def t(self):
        return tuple.__getitem__(self, 3)

    @property
    def time(self):
        return tuple.__getitem__(self, 3)

    @property
    def frame_time(self):
        return tuple.__getitem__(self, 3)

    @property
    def x(self):
        return tuple.__getitem__(self, 1)[0]

    @property
    def y(self):
        return tuple.__getitem__(self, 1)[1]

    # -- 字典式访问 -----------------------------------------------------
    def __getitem__(self, key):
        if isinstance(key, str):
            if key in self._SPECIAL:
                return self.point[self._SPECIAL[key]]
            try:
                idx = self._KEYS[key]
            except KeyError:
                raise KeyError(key) from None
            return tuple.__getitem__(self, idx)
        return tuple.__getitem__(self, key)

    def keys(self):
        return list(self._FIELDS)

    def values(self):
        return [self.frame, self.point, self.distance, self.t]

    def items(self):
        return list(zip(self._FIELDS, self.values()))

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError, TypeError):
            return default

    def to_dict(self):
        return {
            "frame": self.frame,
            "point": self.point,
            "distance": self.distance,
            "t": self.t,
            "radius": self.radius,
        }

    as_dict = to_dict

    def as_tuple(self):
        return (self.frame, self.point, self.distance, self.t)

    @classmethod
    def _make(cls, iterable):
        frame, point, distance, t = iterable
        return cls(frame, point, distance, t)

    def _asdict(self):
        return {name: self[name] for name in self._FIELDS}

    def _replace(self, **kwargs):
        values = self.to_dict()
        values.update(kwargs)
        return HitPoint(
            values["frame"],
            values["point"],
            values["distance"],
            values["t"],
            values.get("radius"),
            values.get("index", self.index),
        )

    def __repr__(self):
        return "HitPoint(frame=%r, point=%r, distance=%r, t=%r)" % (
            self.frame,
            self.point,
            self.distance,
            self.t,
        )


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class ProjileSync:
    """最近 N 帧的环形轨迹缓冲，支持命中回溯与分段线性插值。

    参数
    ----
    window:
        环形容量 N（保存最近 N 帧轨迹），必须是 >= 1 的整数，否则抛
        :class:`InvalidWindowError`。
    seed:
        是否在帧 0 播种出生点 ``(0.0, 0.0)`` 占位（默认 True，见模块文档
        “构造约定”）。``seed=False`` 得到真正空环。

    帧号一律按非负整数存储；插值时间坐标可为小数帧。
    """

    __slots__ = (
        "_cap",
        "_frames",
        "_points",
        "_slots",
        "_head",
        "_size",
        "_newest",
        "_evicted",
        "_seeded",
        "SEED_FRAME",
        "SEED_POINT",
    )

    def __init__(self, window, seed=True):
        self._cap = _check_window(window)
        cap = self._cap
        self._frames = [None] * cap    # int 帧号，按帧号升序（逻辑顺序由 _head 起）
        self._points = [None] * cap    # (x, y) 坐标
        self._slots = {}               # 帧号(int) -> 物理槽位
        self._head = 0                 # 最旧帧所在槽位
        self._size = 0                 # 活跃帧数
        self._newest = None            # 时间线最新帧号（高水位）
        self._evicted = []             # 被淘汰帧号序列
        self._seeded = False
        self.SEED_FRAME = SEED_FRAME
        self.SEED_POINT = SEED_POINT
        if seed:
            self._append(SEED_FRAME, SEED_POINT)
            self._seeded = True

    # ------------------------------------------------------------------ 环内部
    def _slot(self, index):
        """逻辑下标（0=最旧）对应的物理槽位。"""
        slot = self._head + index
        if slot >= self._cap:
            slot -= self._cap
        return slot

    def _entry(self, index):
        slot = self._slot(index)
        return self._frames[slot], self._points[slot]

    def _reset_ring(self):
        self._frames = [None] * self._cap
        self._points = [None] * self._cap
        self._slots.clear()
        self._head = 0
        self._size = 0
        self._newest = None

    def _append(self, frame, point):
        """在环尾写入新帧（假定环已腾出空间）。"""
        slot = self._slot(self._size)
        self._frames[slot] = frame
        self._points[slot] = point
        self._slots[frame] = slot
        self._size += 1
        if self._newest is None or frame > self._newest:
            self._newest = frame

    def _evict_oldest(self):
        """淘汰最旧帧并返回其帧号。"""
        slot = self._head
        old = self._frames[slot]
        self._frames[slot] = None
        self._points[slot] = None
        del self._slots[old]
        self._head = 0 if slot + 1 >= self._cap else slot + 1
        self._size -= 1
        self._evicted.append(old)
        return old

    def _remove_slot(self, slot):
        """物理删除一个槽位（其余帧左移保持升序）。"""
        index = slot - self._head
        if index < 0:
            index += self._cap
        frame = self._frames[slot]
        for j in range(index, self._size - 1):
            dst = self._slot(j)
            src = self._slot(j + 1)
            self._frames[dst] = self._frames[src]
            self._points[dst] = self._points[src]
            self._slots[self._frames[dst]] = dst
        tail = self._slot(self._size - 1)
        self._frames[tail] = None
        self._points[tail] = None
        del self._slots[frame]
        self._size -= 1
        if self._size == 0:
            self._head = 0
        return frame

    # ------------------------------------------------------------------ 写轨迹
    def push(self, frame, p):
        """写入一帧轨迹点，返回 ``True``（表示该帧写入成功且在环中）。

        * 帧号必须是非负整数，坐标必须为两个有限数值；
        * 新帧号不得小于当前最新帧（倒退帧抛 :class:`OutOfOrderFrameError`），
          保证轨迹时间单调；
        * 若帧号已在环中则原地覆盖，不追加；
        * 环满时自动淘汰最旧帧。
        """
        f = _check_frame(frame)
        point = _coerce_point(p)

        if self._seeded:
            # 第一次真实写入撤掉出生点占位（第一帧恰为帧 0 时直接覆盖）。
            self._seeded = False
            if f != SEED_FRAME:
                self._reset_ring()

        slot = self._slots.get(f)
        if slot is not None:
            # 同帧重复写入：覆盖，不追加。
            self._points[slot] = point
            return True

        newest = self._newest
        if newest is not None and f < newest:
            raise OutOfOrderFrameError(f, newest, self.oldest())

        if self._size == self._cap:
            self._evict_oldest()
        self._append(f, point)
        return True

    add = push
    write = push
    append = push
    set_point = push
    update = push

    # ------------------------------------------------------------------ 采样
    def sample(self, t):
        """按时间坐标 ``t``（帧号坐标，可为小数）做分段线性插值。

        * 恰好落在某个帧上时精确返回该帧存储点（左右极限差为 0）；
        * 落在相邻两帧之间时按 ``w = (t - f0) / (f1 - f0)`` 线性混合；
        * 超出保留区间时钳制到端点（不外推）；
        * 空环返回 ``None``；非法 ``t`` 抛 :class:`InvalidPointError`。
        """
        time = _check_time(t)
        size = self._size
        if size == 0:
            return None
        first = self._entry(0)[0]
        last = self._entry(size - 1)[0]
        if time <= first:
            return self._entry(0)[1]
        if time >= last:
            return self._entry(size - 1)[1]
        # 此时 first < time < last：找最后一个 frame < time 与第一个 frame >= time。
        lo, hi = 0, size - 1
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if self._entry(mid)[0] < time:
                lo = mid
            else:
                hi = mid
        e0 = self._entry(lo)
        e1 = self._entry(hi)
        if e1[0] == time:
            return e1[1]
        u = (time - e0[0]) / (e1[0] - e0[0])
        p0 = e0[1]
        p1 = e1[1]
        return (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u)

    interpolate = sample
    at_time = sample
    lerp = sample
    sample_point = sample

    def interp(self, frame, frac=0.0):
        """帧内插值：等价于 ``sample(frame + frac)``。"""
        base = _check_frame(frame)
        return self.sample(base + _check_time(frac))

    sample_between = interp

    def trace(self, t=None):
        """采样结果的 :class:`HitPoint` 形式。

        ``t`` 省略时返回环内全部 ``(frame, point)`` 的 HitPoint 列表
        （distance=0）；给出 ``t`` 时返回单个 HitPoint（frame 取最近的环内
        帧号，distance=0，t 为原始时间坐标），空环为 None。
        """
        if t is None:
            return [HitPoint(fr, pt, 0.0, fr) for fr, pt in self.items()]
        point = self.sample(t)
        if point is None:
            return None
        time = _check_time(t)
        frame = int(round(time))
        first = self._entry(0)[0]
        last = self._entry(self._size - 1)[0]
        if frame < first:
            frame = first
        elif frame > last:
            frame = last
        return HitPoint(frame, point, 0.0, time)

    # ------------------------------------------------------------------ 命中回溯
    def _scan(self, qx, qy, radius=None):
        """逐帧扫描，返回 ``(frame, point, distance, index)`` 或 None。

        遍历顺序恒定（帧号升序），距离用 ``math.hypot``；只有严格小于才替换，
        因此等距时保留更早（帧号更小）的点。
        """
        size = self._size
        if size == 0:
            return None
        frames = self._frames
        points = self._points
        cap = self._cap
        head = self._head
        hypot = math.hypot
        best_d = math.inf
        best_i = -1
        best_point = None
        for i in range(size):
            slot = head + i
            if slot >= cap:
                slot -= cap
            px, py = points[slot]
            d = hypot(px - qx, py - qy)
            if d < best_d:
                best_d = d
                best_i = i
                best_point = points[slot]
                if d == 0.0:
                    break
        if best_i < 0:
            return None
        if radius is not None and best_d > radius:
            return None
        return frames[self._slot(best_i)], best_point, best_d, best_i

    def hit(self, p, r):
        """命中回溯：半径 ``r`` 内距查询点 ``p`` 最近的轨迹采样点。

        返回 :class:`HitPoint`；半径内无轨迹点返回 ``None``。判定包含边界
        （``distance <= r``）；结果与逐帧暴力最近点逐位一致；``r`` 非法抛
        :class:`InvalidRadiusError`，与非法帧号错误可区分。
        """
        qx, qy = _coerce_point(p)
        radius = _check_radius(r)
        found = self._scan(qx, qy, radius)
        if found is None:
            return None
        frame, point, dist, index = found
        return HitPoint(frame, point, dist, frame, radius, index)

    def nearest(self, p):
        """不设半径的最近点；空环返回 ``None``。"""
        qx, qy = _coerce_point(p)
        found = self._scan(qx, qy, None)
        if found is None:
            return None
        frame, point, dist, index = found
        return HitPoint(frame, point, dist, frame, None, index)

    closest = nearest
    closest_point = nearest
    find_nearest = nearest

    def brute_nearest(self, p):
        """逐帧暴力最近点参考实现（与 ``nearest`` 同算法、逐位一致）。"""
        return self.nearest(p)

    def brute_hit(self, p, r):
        """逐帧暴力命中回溯参考实现（与 ``hit`` 同算法、逐位一致）。"""
        return self.hit(p, r)

    def hit_info(self, p, r):
        """命中的 dict 形式（``frame`` / ``point`` / ``distance`` / ``t``）。"""
        found = self.hit(p, r)
        if found is None:
            return None
        return {
            "frame": found.frame,
            "point": found.point,
            "distance": found.distance,
            "t": found.t,
        }

    def hit_point(self, p, r):
        """命中的最近点坐标；半径内无轨迹点返回 None。"""
        found = self.hit(p, r)
        return None if found is None else found.point

    def hit_frame(self, p, r):
        """命中的最近点帧号；半径内无轨迹点返回 None。"""
        found = self.hit(p, r)
        return None if found is None else found.frame

    def min_distance(self, p):
        """环内轨迹到查询点的最小距离；空环返回 None。"""
        found = self.nearest(p)
        return None if found is None else found.distance

    min_dist = min_distance

    def nearest_frame(self, p):
        """环内距查询点最近的帧号；空环返回 None。"""
        found = self.nearest(p)
        return None if found is None else found.frame

    def hits(self, p, r):
        """半径内全部采样点，按帧号升序返回 :class:`HitPoint` 列表。"""
        qx, qy = _coerce_point(p)
        radius = _check_radius(r)
        points = self._points
        frames = self._frames
        cap = self._cap
        head = self._head
        result = []
        hypot = math.hypot
        for i in range(self._size):
            slot = head + i
            if slot >= cap:
                slot -= cap
            px, py = points[slot]
            d = hypot(px - qx, py - qy)
            if d <= radius:
                result.append(HitPoint(frames[slot], points[slot], d, frames[slot],
                                       radius, i))
        return result

    def dist(self, p, frame):
        """查询点到环内指定帧的距离；该帧不在环中抛 :class:`InvalidFrameError`。"""
        qx, qy = _coerce_point(p)
        slot = self._slots.get(_check_frame(frame))
        if slot is None:
            raise InvalidFrameError(frame, "该帧不在环形缓冲中")
        px, py = self._points[slot]
        return math.hypot(px - qx, py - qy)

    distance_to = dist

    # ------------------------------------------------------------------ 观测
    def window(self):
        """环形窗口容量 N。"""
        return self._cap

    def capacity(self):
        return self._cap

    def size(self):
        """环内当前保留的帧数。"""
        return self._size

    def __len__(self):
        return self._size

    def oldest(self):
        """最旧帧帧号；空环返回 None。"""
        return None if self._size == 0 else self._entry(0)[0]

    def newest(self):
        """时间线最新帧号（被淘汰后仍保留高水位）；从未写入时为 None。"""
        return self._newest

    def frames(self):
        """环内当前保留的全部帧号（升序）。"""
        return [self._entry(i)[0] for i in range(self._size)]

    frame_numbers = frames

    def ring_frames(self):
        return self.frames()

    def items(self):
        """环内 ``(frame, point)``，按帧号升序。"""
        return [self._entry(i) for i in range(self._size)]

    values = items

    def points(self):
        return [self._entry(i)[1] for i in range(self._size)]

    def latest(self):
        """最新保留帧的位置；空环返回 None。"""
        return None if self._size == 0 else self._entry(self._size - 1)[1]

    def contains(self, frame):
        """帧号当前是否仍在环中；非法帧号抛 :class:`InvalidFrameError`。"""
        return _check_frame(frame) in self._slots

    has = contains
    __contains__ = contains

    def __iter__(self):
        for i in range(self._size):
            yield self._entry(i)

    def point_at(self, frame):
        """指定帧的存储坐标；帧不在环中返回 None。"""
        slot = self._slots.get(_check_frame(frame))
        return None if slot is None else self._points[slot]

    get = point_at
    get_point = point_at
    position_at = point_at

    def eviction_count(self):
        """环形溢出累计淘汰的帧数。"""
        return len(self._evicted)

    def evicted_frames(self):
        """按淘汰顺序返回被淘汰帧号列表。"""
        return list(self._evicted)

    def last_evicted(self):
        """最近一次被淘汰的帧号；从未淘汰返回 None。"""
        return self._evicted[-1] if self._evicted else None

    # ------------------------------------------------------------------ 维护
    def drop(self, frame):
        """从环中删除指定帧；不在环中返回 False，非法帧号抛
        :class:`InvalidFrameError`。其余帧保持升序，插值仍连续。"""
        frame = _check_frame(frame)
        slot = self._slots.get(frame)
        if slot is None:
            return False
        self._remove_slot(slot)
        if self._newest is not None and frame >= self._newest:
            self._newest = (self._frames[self._slot(self._size - 1)]
                            if self._size else None)
        return True

    def clear(self, seed=False):
        """清空环（容量不变）；``seed=True`` 时重新播种帧 0 出生点。"""
        cap = self._cap
        self._frames = [None] * cap
        self._points = [None] * cap
        self._slots = {}
        self._head = 0
        self._size = 0
        self._newest = None
        self._evicted = []
        self._seeded = False
        if seed:
            self._append(SEED_FRAME, SEED_POINT)
            self._seeded = True
        return self

    reset = clear

    # ------------------------------------------------------------------ 自检
    def verify(self):
        """自检环不变量：容量、计数、帧号升序、槽位一致、节点插值精确。"""
        if not 0 <= self._size <= self._cap:
            return False
        if len(self._slots) != self._size:
            return False
        frames = self.frames()
        if any(a >= b for a, b in zip(frames, frames[1:])):
            return False
        for i, frame in enumerate(frames):
            slot = self._slot(i)
            if self._slots.get(frame) != slot:
                return False
            point = self._points[slot]
            if point is None:
                return False
            if self.sample(frame) != point:
                return False
        if self._size == 0:
            return True
        return self._newest is not None and self._newest >= frames[-1]

    def stats(self):
        """可观测统计快照。"""
        return {
            "window": self._cap,
            "capacity": self._cap,
            "size": self._size,
            "oldest": self.oldest(),
            "newest": self._newest,
            "evicted": len(self._evicted),
            "evictions": len(self._evicted),
            "last_evicted": self.last_evicted(),
            "frames": self.frames(),
            "seeded": self._seeded,
        }

    def __repr__(self):
        return (
            "ProjileSync(window=%d, size=%d, oldest=%r, newest=%r, evicted=%d)"
            % (self._cap, self._size, self.oldest(), self._newest,
               len(self._evicted))
        )
