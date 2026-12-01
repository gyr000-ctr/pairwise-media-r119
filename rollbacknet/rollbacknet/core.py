"""rollbacknet 核心 API（初始未实现，仅标准库）。"""


class RollbackNet:
    def __init__(self, window):
        """构造"""
        raise NotImplementedError

    def save(self, frame, state):
        """存快照"""
        raise NotImplementedError

    def rollback(self, frame):
        """回滚"""
        raise NotImplementedError
