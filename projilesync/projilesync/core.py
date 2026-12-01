"""projilesync 核心 API（初始未实现，仅标准库）。"""


class ProjileSync:
    def __init__(self, window):
        """构造"""
        raise NotImplementedError

    def push(self, frame, p):
        """写轨迹"""
        raise NotImplementedError

    def hit(self, p, r):
        """命中回溯"""
        raise NotImplementedError
