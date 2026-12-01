"""savering 核心 API（初始未实现，仅标准库）。"""


class SaveRing:
    def __init__(self, slot):
        """构造"""
        raise NotImplementedError

    def save(self, payload):
        """存档"""
        raise NotImplementedError

    def latest(self):
        """最新载荷"""
        raise NotImplementedError
