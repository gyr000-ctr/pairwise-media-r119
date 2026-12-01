# rollbacknet

## 题面（可直接粘贴）

回滚网络（环形状态快照 + 预测确认）。约束：必须用环形快照缓存最近 N 帧状态，回滚后重放到当前帧的状态与直接模拟逐字段一致（≤1e-12）；快照环必须覆盖最大回滚帧数（不足时拒绝回滚并报错，可测）；预测帧被确认后必须被标记且不得再回滚（可测）；环形缓冲溢出必须淘汰最旧帧（可测）；10 万帧不超过 700 ms；非法回滚帧数与非法窗口大小可区分报错。 工作目录为仓库内的 rollbacknet/。 验收：cd rollbacknet && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd rollbacknet && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

## 实现与验证（交付说明）

当前：**38 passed** = `tests/test_core.py` 原有 15 个参数化用例全部通过
+ `tests/test_rollbacknet_spec.py` 针对题面每条约束新增 23 个用例。
实现仅使用 Python 标准库（`copy`、`typing`）。

```bash
cd rollbacknet && python -m pytest tests -q   # 38 passed
```

### 公共 API（`rollbacknet.RollbackNet`）

```python
net = RollbackNet(window)                          # window=环形容量 N，必须是 >=1 的整数
net.window() -> int                                # 容量 N
net.save(frame, state) -> bool                     # 存/覆盖一帧快照（写入即深拷贝）
net.predict(frame, state=None, action=None) -> bool# 写入预测帧，标记 predicted
net.confirm(frame, state=None) -> bool              # 确认帧 -> confirmed（标记粘性）
net.rollback(frame, *, replay=None) -> dict        # 回滚到绝对帧，返回目标帧状态副本
net.rollback_count(count, *, replay=None)          # 按“回滚帧数”回滚：latest - count
net.replay(from_frame=None, to_frame=None, step=None)  # 按记录动作逐帧重放到当前帧
net.advance(frame, action=None, state=None)        # 推进一帧（别名 step/simulate/tick）
net.set_step(step_fn)                              # 绑定 step(state, action) -> new_state
net.can_rollback(frame) -> bool                    # 不抛错的回滚可行性判断
net.oldest()/newest()/size()/frames()/ring_frames()
net.snapshot(frame) -> state | None                # 帧状态深拷贝
net.status(frame) -> "saved" | "predicted" | "confirmed" | None
net.is_confirmed(frame)/confirmed_frames()/predicted_frames()
net.eviction_count()/evicted_frames()/last_evicted()
net.stats()
# 可选构造参数：RollbackNet(window, step=step_fn, max_rollback=K, auto_replay=False)
```

兼容性约定：构造时播种帧 0 根快照 `{}`，因此全新实例 `oldest() == 0`（int）、
`rollback(0)` 返回 dict——这与原 `test_core.py` 多个 lambda 在同一个元组里
两次调用 `_r()`（两个相互独立的实例）的写法一致；显式 `save(0, state)`
会原地覆盖根快照。

### 题面约束对照

| 约束 | 实现与可测入口 |
| --- | --- |
| 环形快照缓存最近 N 帧 | 定长环形数组 `_buf` + 帧号→槽位字典，O(1) 写入/查找；`window()`/`size()`/`oldest()`/`frames()`/`ring_frames()` |
| 回滚后重放到当前帧与直接模拟逐字段一致（≤1e-12） | 快照与读出均做结构性深拷贝（浮点按位保留）；`replay` 以与直接模拟完全相同的 `step(state, action)` 序列逐帧重算并回写环内快照。测试用随机浮点 + 嵌套 dict/list 动力学验证：最大字段差 **0.0**（位级一致） |
| 快照环覆盖最大回滚帧数，不足拒绝回滚并报错 | 目标帧不在环中（从未保存/已淘汰/未来帧）抛 `SnapshotMissingError`（`InvalidRollbackError` → `ValueError`），异常携带 `frame/oldest/newest/capacity` 与中文说明；`can_rollback()` 同步返回 False；另支持 `max_rollback` 距离上限 |
| 预测帧确认后必须标记且不得再回滚 | `predict` 置 `predicted`；`confirm` 置 `confirmed` 且标记粘性（重复 confirm、后续同帧 save 均不降级）；`rollback` 到 confirmed 抛 `ConfirmedFrameLockedError`，`can_rollback` 返回 False；`confirmed_frames()` 可枚举 |
| 环形缓冲溢出淘汰最旧帧 | 环满时覆盖环首槽位并推进 head，被淘汰帧号按顺序记入 `evicted_frames()`；单调帧流下即淘汰最小帧号（测试验证 window=5 写 20 帧后保留 `[15..19]`、淘汰序列 `[0..14]`） |
| 10 万帧 ≤ 700 ms | `__slots__` 帧记录 + 定长环 + 快速结构拷贝；实测 10 万次 `save`（含嵌套 list/dict 状态）约 **60–131 ms**；绑定步进的 10 万次 `advance` + 每万帧回滚重放的混合负载约 **370 ms**（均远低于 700 ms） |
| 非法回滚帧数与非法窗口大小可区分报错 | `InvalidWindowError`（构造期 `window` 非正整数）与 `InvalidFrameError`（负/非整数帧号）、`InvalidRollbackError`（回滚目标或回滚帧数非法、覆盖不足、确认锁定）为互不隶属的兄弟类型，全部继承 `ValueError`，各有 `code` 与中文消息；并导出 `WindowSizeError`、`RollbackError`、`RollbackWindowExceeded`、`PredictionLockedError` 等别名 |

### 错误类型层次

```
ValueError
└── RollbackNetError (code="rollback_net_error")
    ├── InvalidWindowError        code="invalid_window"   非法窗口大小
    ├── InvalidFrameError         code="invalid_frame"    非法帧号
    └── InvalidRollbackError      code="invalid_rollback" 非法回滚帧/帧数
        ├── SnapshotMissingError        code="snapshot_missing"   环覆盖不足
        └── ConfirmedFrameLockedError   code="confirmed_locked"   确认帧锁定
```

