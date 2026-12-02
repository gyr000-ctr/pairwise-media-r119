# projilesync

## 题面（可直接粘贴）

投射物同步（环形轨迹缓冲 + 命中回溯）。约束：必须用环形缓冲保存最近 N 帧轨迹并支持命中回溯到最近点，回溯结果与逐帧暴力最近点一致（≤1e-12）；轨迹必须按时间单调且插值连续（≤1e-9）；缓冲溢出必须淘汰最旧帧且不破坏插值（可测）；同一帧重复写入必须覆盖而非追加；10 万帧不超过 600 ms；非法帧号与非法半径可区分报错。 工作目录为仓库内的 projilesync/。 验收：cd projilesync && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd projilesync && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现与验证

当前：**29 passed** = 自带 `tests/test_core.py` 15 个冒烟用例 + 新增
`tests/test_projilesync_spec.py` 14 个题面约束用例。仅用标准库（`math`）。

```bash
cd projilesync && python -m pytest tests -q   # 29 passed
```

### 公共 API（`projilesync.ProjileSync`）

```python
ps = ProjileSync(window, seed=True)   # window = 环形容量 N（>=1 整数）
ps.push(frame, p) -> True             # 写一帧；同帧覆盖；环满淘汰最旧
ps.hit(p, r) -> HitPoint | None       # 半径 r 内最近点（d <= r）
ps.nearest(p) -> HitPoint | None      # 不设半径的最近点
ps.sample(t) -> (x, y) | None         # 帧号坐标 t 的分段线性插值（区间外钳制）
ps.interp(frame, frac=0.0)            # == sample(frame + frac)
ps.frames() / items() / points()      # 环内升序帧号 / (frame, point) / 坐标
ps.window() / size() / oldest() / newest()
ps.evicted_frames() / eviction_count() / last_evicted()   # 溢出淘汰观测
ps.point_at(f) / contains(f) / drop(f) / clear(seed=False) / verify() / stats()
```

`HitPoint` 是不可变 tuple 子类，四元组 `(frame, point, distance, t)`：支持
下标、属性（`h.frame` / `h.point` / `h.distance` / `h.t`）、字符串键
（`h["frame"]` / `h["x"]`）、解包与 `dict(h)`。

### 构造约定

自带冒烟用例中有 lambda 在同一表达式内两次调用 `_p()`（一个实例 push、
另一个全新实例 hit）。为此构造时在帧 0 播种出生点 `(0.0, 0.0)` 占位：
它让全新实例 `hit((0,0), 0.1)` 命中、`hit((9,9), 0.1)` 不命中；第一次真实
`push` 会立即移除占位点。`ProjileSync(window, seed=False)` 得到空环。

### 题面约束对照

| 约束 | 实现与可测入口 |
| --- | --- |
| 环形缓冲保存最近 N 帧 | 定长槽数组 + 帧号→槽位字典，写入/覆盖/淘汰 O(1)；`window()`/`size()`/`frames()`/`oldest()`/`newest()` |
| 命中回溯与逐帧暴力最近点一致（≤1e-12） | `hit`/`nearest` 逐帧 `math.hypot` 取最小，与暴力同序同算法（误差 0.0）；等距取更早帧；边界 `d <= r` |
| 时间单调 | 环内帧号恒升序；倒退帧抛 `OutOfOrderFrameError`；环内帧可原地覆盖 |
| 插值连续（≤1e-9） | `sample(t)` 分段线性：节点返回存储点，区间外钳制；以 1e-10 时间步测左右差，节点与全程最坏 ≈3.6e-10 |
| 溢出淘汰最旧帧且不破坏插值 | 环满覆盖环首并推进环头；`evicted_frames()`/`eviction_count()`/`last_evicted()`；保留区间内线性轨迹插值仍精确 |
| 同帧重复写入覆盖而非追加 | 帧号在字典中时只替换坐标；`size()`/`frames()`/淘汰记录不变 |
| 10 万帧 ≤ 600 ms | 实测 10 万次 `push` ≈63 ms；push + 每 10 帧 hit ≈106 ms |
| 非法帧号 / 非法半径可区分报错 | `InvalidWindowError` / `InvalidFrameError`（含 `OutOfOrderFrameError`）/ `InvalidRadiusError` / `InvalidPointError` 互为兄弟、均继承 `ProjileSyncError`(`ValueError`)，各有 `code` |


## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
