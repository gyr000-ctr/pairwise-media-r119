# rollbacknet

## 题面（可直接粘贴）

回滚网络（环形状态快照 + 预测确认）。约束：必须用环形快照缓存最近 N 帧状态，回滚后重放到当前帧的状态与直接模拟逐字段一致（≤1e-12）；快照环必须覆盖最大回滚帧数（不足时拒绝回滚并报错，可测）；预测帧被确认后必须被标记且不得再回滚（可测）；环形缓冲溢出必须淘汰最旧帧（可测）；10 万帧不超过 700 ms；非法回滚帧数与非法窗口大小可区分报错。 工作目录为仓库内的 rollbacknet/。 验收：cd rollbacknet && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd rollbacknet && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

当前：**47 passed**（`tests/test_core.py` 原有 15 个用例 + `tests/test_rollbacknet_spec.py`
针对题面每条约束新增 32 个用例），实测约 0.1 s。

## 设计

### API

```python
net = RollbackNet(window, max_rollback=None)  # 窗口 N，最大回滚帧数默认为 N-1
net.save(frame, state)      # 存快照，返回 True
net.confirm(frame)          # 确认直到该帧（标记预测帧），返回是否新标记
net.rollback(frame)         # 回滚到该帧，返回状态深拷贝并截断其后快照
net.replay(frame, until, step)  # 回滚后用 step(frame, state) 确定性地重放

net.window() / net.max_rollback()          # 容量 / 回滚距离上限
net.oldest() / net.newest() / net.current()  # 环中最旧 / 最新帧号
net.size() / net.frames()                    # 环中快照数量 / 帧号列表（升序）
net.snapshot(frame) / net.is_confirmed(frame)  # 读取快照 / 确认状态
```

构造时在环中种下第 0 帧根快照 `{}`，因此新实例即可满足
`oldest() == 0`、`size() == 1`、`rollback(0)` 返回 `dict` 的契约。

### 约束映射

| 题面约束 | 实现与测试 |
| --- | --- |
| 环形快照缓存最近 N 帧 | `deque` 有序帧号环 + `dict` 帧号→`[状态, 已确认]`；`size() == min(N, 已存帧数)`，内存 O(N)。`test_ring_keeps_only_latest_window_frames` |
| 回滚重放与直接模拟逐字段一致（≤1e-12） | 快照深拷贝隔离，确定性 `step` 重放；测试含浮点、嵌套 dict/list/tuple/set，逐字段最大绝对误差 ≤1e-12。`test_replay_after_rollback_matches_direct_simulation`、`test_replay_helper_matches_direct_simulation` |
| 快照环必须覆盖最大回滚帧数，不足拒绝报错 | `max_rollback` 默认 `N-1`；构造时 `max_rollback > N-1` 直接 `WindowError`；回滚距离超过上限或目标已被淘汰时 `RollbackError`（消息含"覆盖"）。`test_max_rollback_must_fit_in_window`、`test_rollback_rejects_uncovered_frame`、`test_rollback_rejects_excess_distance_even_if_present` |
| 预测帧确认后必须被标记且不得再回滚 | `confirm(frame)` 将 ≤frame 的保留帧标记；`is_confirmed()` 可查；回滚到已确认帧、或回滚会丢弃任何已确认帧 → `ConfirmedError`；`confirm` 返回是否新标记。`test_confirm_marks_frames_and_blocks_rollback` |
| 环形缓冲溢出淘汰最旧帧 | 满窗口后追加新帧 `popleft()` 淘汰最旧并删除其快照；已淘汰帧的 `snapshot`/`save` 抛 `FrameError`。`test_ring_overflow_evicts_oldest_frame`、`test_ring_capacity_never_exceeds_window` |
| 10 万帧 ≤ 700 ms | `_clone` 快速路径深拷贝（标量直传、容器递归、其余 `deepcopy` 兜底）；100k saves best-of-5 ≈ 68 ms。`test_100k_frames_under_700ms` |
| 非法回滚帧数与非法窗口大小可区分报错 | 四个独立 `ValueError` 子类：`WindowError`（窗口/`max_rollback` 配置）、`FrameError`（帧号类型/负数/跳跃/已淘汰）、`RollbackError`（目标越界/未覆盖/超距）、`ConfirmedError(RollbackError)`（与已确认帧冲突）。`test_error_types_are_distinguishable`、`test_invalid_frame_numbers` |

### 其他语义

- `save` 只接受"最新帧 + 1"的新帧（拒绝跳跃），但允许覆盖环中已存在且未确认的帧；
  覆盖已确认帧 → `ConfirmedError`。
- `rollback` 返回深拷贝，调用方后续修改状态或返回值都不会污染快照环。
- 已确认帧仍可作为环形缓冲的淘汰对象（确认不等于永久保留），但永不参与回滚。
- `replay(frame, until, step)` 是 `rollback` + 逐步 `step` + `save` 的便捷封装；
  `step` 必须为确定性纯函数，这是"重放 == 直接模拟"的前提。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
