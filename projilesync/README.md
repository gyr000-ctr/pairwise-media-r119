# projilesync

## 题面（可直接粘贴）

投射物同步（环形轨迹缓冲 + 命中回溯）。约束：必须用环形缓冲保存最近 N 帧轨迹并支持命中回溯到最近点，回溯结果与逐帧暴力最近点一致（≤1e-12）；轨迹必须按时间单调且插值连续（≤1e-9）；缓冲溢出必须淘汰最旧帧且不破坏插值（可测）；同一帧重复写入必须覆盖而非追加；10 万帧不超过 600 ms；非法帧号与非法半径可区分报错。 工作目录为仓库内的 projilesync/。 验收：cd projilesync && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd projilesync && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
