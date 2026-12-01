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
