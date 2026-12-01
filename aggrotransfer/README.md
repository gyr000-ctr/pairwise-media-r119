# aggrotransfer

## 题面（可直接粘贴）

仇恨转移（链式转移 + 上限 + 时间窗）。约束：必须按链式规则把转出方仇恨按比例转移给链上相邻目标，转移后总量守恒（≤1e-12）且单目标不超过上限（超出部分继续沿链转移，可测）；转移只允许在时间窗内发生（窗口外拒绝并标记，可测）；链成环时必须报错；同值目标按加入序稳定；10 万次转移不超过 400 ms；非法转移比例与非法上限可区分报错。 工作目录为仓库内的 aggrotransfer/。 验收：cd aggrotransfer && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd aggrotransfer && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
