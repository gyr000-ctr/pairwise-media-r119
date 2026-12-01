"""replaylog 核心 API（初始未实现，仅标准库）。"""


class ReplayLog:
    def __init__(self, keyint):
        """构造"""
        raise NotImplementedError

    def record(self, frame, state):
        """记录"""
        raise NotImplementedError

    def seek(self, frame):
        """跳转"""
        raise NotImplementedError
