"""aggrotransfer —— 仇恨链式转移（链式转移 + 上限 + 时间窗）。

仅使用 Python 标准库。

语义总览
--------
* ``AggroTransfer(ratio, cap)`` 是一个仇恨链转移器：
  - ``ratio`` 为每次转移按转出方当前仇恨转出的比例，合法域 ``(0, 1]``；
  - ``cap`` 为链上每个节点（含转出方转移后的余量）的单节点仇恨上限，
    合法域 ``(0, +inf]``（``inf`` 表示无上限）。
  非法比例抛 :class:`InvalidRatioError`，非法上限抛 :class:`InvalidCapError`，
  二者是互不继承的 :class:`AggroTransferError`（``ValueError`` 子类）兄弟，
  可按类型 / ``code`` 区分捕获；旧的 ``pytest.raises(ValueError)`` 依然有效。
* ``link(a, b)`` 建立有向链边 ``a -> b``（``a`` 的相邻链上目标为 ``b``）。
  边按加入序保序；重复链接幂等返回 ``True``。若加入该边会使链成环
  （``b`` 已可沿链到达 ``a``，含自环），默认拒绝并**标记**环事件、返回
  ``False``；``link(a, b, strict=True)``（或 :meth:`add_link`）则抛
  :class:`ChainCycleError`。
* ``add(name, amount)`` 给节点累加仇恨；负量 / NaN / 非数值抛
  :class:`InvalidAmountError``。
* ``transfer(a, t=0.0)`` 在时刻 ``t`` 执行一次链式转移：
  1. 时间窗校验：默认窗口为 ``(-inf, +inf)``（任何时刻都允许）；可用
     :meth:`set_window` 配置闭区间 ``[start, end]``。窗口外拒绝执行、记录
     拒绝标记（``rejections`` / ``last_rejection`` / ``rejection_count``）
     并抛 :class:`WindowClosedError`（不产生任何状态变更）。
  2. 按 ``ratio`` 把转出方 ``a`` 的部分仇恨送入链；若转出方转移后的余量
     超过 ``cap``，超出部分同样沿链排出（上限是所有节点的硬约束）。
  3. 链上各相邻目标按等权比例分配；某目标到达 ``cap`` 后，其未能接收的
     溢出量继续沿该目标的下游链边转移（按可达子图稳定拓扑序聚合流入的
     水位式级联），直到全部落位或整条可达链容量耗尽（记为 ``gap``，
     绝不静默丢失）。
  4. 转移后返回 ``{节点名: 仇恨量}`` 的全量快照（按节点加入序稳定）；
     容量充足时总量守恒，误差 ≤ 1e-12（浮点残差用 ``math.fsum`` 收口）。
* ``chain(a)`` 返回从 ``a`` 出发沿链（加入序、稳定 DFS）可达的有序节点
  列表（含 ``a``；未知节点返回 ``[]``）；``neighbors(a)`` 返回直接相邻目标。
* 同值（等权 / 并列）目标一律按加入序稳定处理，结果可逐位复现。
* 热路径为 O(链上可达节点数)，10 万次转移在普通链上远低于 400 ms。
"""

from __future__ import annotations

import math
from typing import Any, Optional

__all__ = [
    "AggroTransfer",
    "AggroTransferError",
    "InvalidRatioError",
    "InvalidCapError",
    "InvalidAmountError",
    "InvalidTimeError",
    "InvalidWindowError",
    "ChainCycleError",
    "WindowClosedError",
    "TransferRejected",
    # 语义别名，便于不同测试/调用习惯按名导入
    "RatioError",
    "CapError",
    "AmountError",
    "CycleError",
    "WindowError",
    "OutsideWindowError",
    "AggroChain",
]

_TOL = 1e-12
_INF = math.inf
_NEG_INF = -math.inf


# ---------------------------------------------------------------------------
# 可区分的错误类型（均为 ValueError 子类，兼容旧的 ValueError 捕获）
# ---------------------------------------------------------------------------


class AggroTransferError(ValueError):
    """aggrotransfer 所有校验/规则错误的基类。"""

    code = "aggro_transfer_error"

    def __init__(self, message: str = "", *, code: Optional[str] = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class InvalidRatioError(AggroTransferError):
    """非法转移比例：ratio 必须是有限数值且 0 < ratio <= 1。"""

    code = "invalid_ratio"

    def __init__(self, ratio: Any) -> None:
        self.value = ratio
        super().__init__(
            "非法转移比例 ratio=%r：必须是有限数值且满足 0 < ratio <= 1" % (ratio,),
            code=self.code,
        )


class InvalidCapError(AggroTransferError):
    """非法仇恨上限：cap 必须是数值且 cap > 0（允许 inf 表示无上限）。"""

    code = "invalid_cap"

    def __init__(self, cap: Any) -> None:
        self.value = cap
        super().__init__(
            "非法仇恨上限 cap=%r：必须是大于 0 的数值（NaN/负数/0 均非法，"
            "inf 表示无上限）" % (cap,),
            code=self.code,
        )


class InvalidAmountError(AggroTransferError):
    """非法仇恨增量：amount 必须是有限的非负数值。"""

    code = "invalid_amount"

    def __init__(self, amount: Any) -> None:
        self.value = amount
        super().__init__(
            "非法仇恨增量 amount=%r：必须是有限的非负数值" % (amount,),
            code=self.code,
        )


class InvalidTimeError(AggroTransferError):
    """非法时间戳 t：必须是有限数值。"""

    code = "invalid_time"

    def __init__(self, t: Any) -> None:
        self.value = t
        super().__init__("非法时间戳 t=%r：必须是有限数值" % (t,), code=self.code)


class InvalidWindowError(AggroTransferError):
    """非法时间窗：边界必须是数值或 None，且 start <= end。"""

    code = "invalid_window"


class ChainCycleError(AggroTransferError):
    """链成环：添加该边会使链式图出现环。"""

    code = "chain_cycle"

    def __init__(self, a: Any, b: Any) -> None:
        self.source = a
        self.target = b
        super().__init__(
            "链成环：拒绝添加链边 %r -> %r（%r 已可沿链到达 %r）" % (a, b, b, a),
            code=self.code,
        )


class WindowClosedError(AggroTransferError):
    """转移发生在时间窗之外，已拒绝并标记。"""

    code = "window_closed"

    def __init__(self, t: float, window: tuple, marker: dict) -> None:
        self.t = t
        self.window = window
        self.marker = marker
        start, end = window
        super().__init__(
            "时间窗拒绝：时刻 t=%r 不在允许窗口 [%r, %r] 内；本次转移未执行"
            % (t, start, end),
            code=self.code,
        )


# 别名
RatioError = InvalidRatioError
CapError = InvalidCapError
AmountError = InvalidAmountError
CycleError = ChainCycleError
WindowError = InvalidWindowError
OutsideWindowError = WindowClosedError
TransferRejected = WindowClosedError


# ---------------------------------------------------------------------------
# 数值校验
# ---------------------------------------------------------------------------


def _as_real(value: Any) -> float:
    """把 int/float（含 bool）转为 float；其它类型抛 TypeError。"""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    raise TypeError("不是数值: %r" % (value,))


def _check_ratio(ratio: Any) -> float:
    try:
        r = _as_real(ratio)
    except TypeError:
        raise InvalidRatioError(ratio) from None
    if not math.isfinite(r) or r <= 0.0 or r > 1.0:
        raise InvalidRatioError(ratio)
    return r


def _check_cap(cap: Any) -> float:
    try:
        c = _as_real(cap)
    except TypeError:
        raise InvalidCapError(cap) from None
    if math.isnan(c) or c <= 0.0:
        raise InvalidCapError(cap)
    # inf 合法（无上限）；-inf 会被 c <= 0 拦下。
    return c


def _check_amount(amount: Any) -> float:
    try:
        x = _as_real(amount)
    except TypeError:
        raise InvalidAmountError(amount) from None
    if not math.isfinite(x) or x < 0.0:
        raise InvalidAmountError(amount)
    return x


def _check_time(t: Any) -> float:
    try:
        x = _as_real(t)
    except TypeError:
        raise InvalidTimeError(t) from None
    if not math.isfinite(x):
        raise InvalidTimeError(t)
    return x


def _check_bound(bound: Any, name: str) -> Optional[float]:
    if bound is None:
        return None
    try:
        x = _as_real(bound)
    except TypeError:
        raise InvalidWindowError("%s 必须是数值或 None: %r" % (name, bound)) from None
    if math.isnan(x):
        raise InvalidWindowError("%s 不能是 NaN: %r" % (name, bound))
    # ±inf 边界允许（等价于该侧无界）。
    return x


# ---------------------------------------------------------------------------
# 链状态与级联算法
# ---------------------------------------------------------------------------


class _ChainState:
    """一个转移器实例的全部可变状态。"""

    __slots__ = (
        "ratio",
        "cap",
        "window_start",
        "window_end",
        "window_inclusive",
        "node_order",
        "edges",
        "balances",
        "rejections",
        "cycle_marks",
        "transfer_count",
        "link_count",
        "last_result",
        "last_gap",
        "last_moved",
        "graph_version",
        "topo_cache",
    )

    def __init__(self, ratio: float, cap: float,
                 window_start: Optional[float], window_end: Optional[float],
                 window_inclusive: bool) -> None:
        self.ratio = ratio
        self.cap = cap
        self.window_start = _NEG_INF if window_start is None else window_start
        self.window_end = _INF if window_end is None else window_end
        self.window_inclusive = window_inclusive
        # 节点首次出现（link/add）的顺序，保证同值目标稳定。
        self.node_order: list[Any] = []
        # node -> 有序去重的直接后继列表（加入序）。
        self.edges: dict[Any, list[Any]] = {}
        self.balances: dict[Any, float] = {}
        # 窗口外拒绝标记（dict 列表，最新在后）。
        self.rejections: list[dict] = []
        # 成环拒绝标记。
        self.cycle_marks: list[dict] = []
        self.transfer_count = 0
        self.link_count = 0
        self.last_result: Optional[dict] = None
        self.last_gap = 0.0
        self.last_moved = 0.0
        # 链图版本：每次成功加边 / reset 递增，用于失效拓扑序缓存。
        self.graph_version = 0
        # source -> (graph_version, 可达节点拓扑序，含 source 且 source 在首位)
        self.topo_cache: dict[Any, tuple] = {}

    # -- 节点/边 -----------------------------------------------------------

    def ensure_node(self, name: Any) -> None:
        if name not in self.balances:
            self.balances[name] = 0.0
            self.node_order.append(name)
        self.edges.setdefault(name, [])

    def reaches(self, start: Any, target: Any) -> bool:
        """沿有向边从 ``start`` 是否可到达 ``target``（``start==target`` 为真）。"""
        if start == target:
            return True
        seen = {start}
        stack = list(self.edges.get(start, ()))
        while stack:
            cur = stack.pop()
            if cur == target:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(self.edges.get(cur, ()))
        return False

    def add_edge(self, a: Any, b: Any, strict: bool) -> bool:
        """尝试添加 a->b；成环时按 strict 决定抛错或标记并返回 False。"""
        self.ensure_node(a)
        self.ensure_node(b)
        successors = self.edges[a]
        if b in successors:
            return True  # 幂等
        # 加入 a->b 成环 当且仅当 b 已能沿链到达 a（含 a==b 自环）。
        if self.reaches(b, a):
            marker = {
                "source": a,
                "target": b,
                "reason": "cycle",
                "accepted": False,
            }
            self.cycle_marks.append(marker)
            if strict:
                raise ChainCycleError(a, b)
            return False
        successors.append(b)
        self.link_count += 1
        self.graph_version += 1
        self.topo_cache.clear()
        return True

    def reachable_topo(self, source: Any) -> list[Any]:
        """从 ``source`` 可达子图的稳定拓扑序（``source`` 在首位）。

        图在 link 层保证无环，故拓扑序存在。同层节点按加入序（``node_order``）
        决胜，保证“同值目标按加入序稳定”的结果可逐位复现。拓扑序按
        ``graph_version`` 缓存：任何加边都会使旧序失效。热路径只需一次
        O(V+E) 遍历，级联按此序聚合流入，避免 FIFO 工作列表在稠密
        DAG 上按扇出指数膨胀。
        """
        cached = self.topo_cache.get(source)
        if cached is not None and cached[0] == self.graph_version:
            return cached[1]
        if source not in self.edges:
            order: list[Any] = [source] if source in self.balances else []
            self.topo_cache[source] = (self.graph_version, order)
            return order
        # 可达集（不含跨出可达集的节点）。
        reachable: set[Any] = {source}
        stack = [source]
        while stack:
            cur = stack.pop()
            for nxt in self.edges.get(cur, ()):
                if nxt not in reachable:
                    reachable.add(nxt)
                    stack.append(nxt)
        # 在这个 DAG 上做 Kahn 拓扑排序；初始排序键用加入序，保持稳定。
        indeg = {n: 0 for n in reachable}
        for u in reachable:
            for v in self.edges.get(u, ()):
                if v in reachable:
                    indeg[v] += 1
        pos = {n: i for i, n in enumerate(self.node_order)}
        ready = sorted((n for n in reachable if indeg[n] == 0), key=pos.__getitem__)
        order = []
        while ready:
            n = ready.pop(0)
            order.append(n)
            for v in self.edges.get(n, ()):
                if v not in reachable:
                    continue
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
            ready.sort(key=pos.__getitem__)  # 保持稳定（同层按加入序）
        if len(order) != len(reachable):  # 兜底：不应发生（link 层已拒绝环）
            raise ChainCycleError(source, "<cycle>")
        self.topo_cache[source] = (self.graph_version, order)
        return order

    def chain_path(self, a: Any) -> list[Any]:
        """从 a 出发的稳定 DFS 可达序列（a 在首位；未知节点返回 []）。"""
        if a not in self.balances:
            return []
        out: list[Any] = []
        seen = set()
        stack: list[Any] = [a]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            out.append(cur)
            succ = self.edges.get(cur, ())
            for nxt in reversed(succ):  # 逆序压栈，保证按加入序正向访问
                if nxt not in seen:
                    stack.append(nxt)
        return out

    # -- 时间窗 ------------------------------------------------------------

    def in_window(self, t: float) -> bool:
        if self.window_inclusive:
            return self.window_start <= t <= self.window_end
        return self.window_start < t < self.window_end

    def window_tuple(self) -> tuple:
        return (self.window_start, self.window_end)


def _snapshot(state: _ChainState) -> dict:
    """按节点加入序返回余额快照（值为 float）。"""
    balances = state.balances
    return {name: float(balances[name]) for name in state.node_order}


def _route_cascade(state: _ChainState, source: Any, amount: float) -> float:
    """把 ``amount`` 的仇恨沿链级联分配，遵守每节点 cap。

    源点把转出量按其直接后继数量等权比例分出（同值并列按加入序）；每个
    接收节点先按自身剩余容量吸收，触顶后未能接收的溢出量继续沿该节点的
    下游链边等权分出。所有分配写入 ``state.balances``。

    与逐条 FIFO 工作项不同，这里按源点可达子图的**稳定拓扑序**一次聚合
    每个节点的全部流入后再吸水：DAG 上每个节点的所有前驱都排在它之前，
    因此流入在它被处理前已完全确定。这避免了稠密 DAG 上同一节点经多条
    路径产生的工作项按扇出指数膨胀（那种膨胀会让内部步数保护提前截断，
    把本可落位的量误记为 gap）。容量充足时等价于水位法。

    返回整条可达链容量耗尽后仍无法落位的缺口量（链尾溢出，绝不静默丢失）。
    """
    if amount <= 0.0:
        return 0.0

    cap = state.cap
    cap_finite = math.isfinite(cap)
    edges = state.edges
    balances = state.balances
    succs = edges.get(source)
    if not succs:
        # 源点没有链上相邻目标：无处可转，全部记为缺口（调用方守恒收口）。
        # 注意：调用方已把源点自身余量压到 cap，故 gap 承载的是“无处置放”
        # 的量，快照 + gap 仍守恒；若这里改为 no-op，源点余量会保持在
        # 超 cap 状态，反而违反“单目标不超过上限”的硬约束。
        return amount

    order = state.reachable_topo(source)
    inflow = {name: 0.0 for name in order}
    share0 = amount / len(succs)
    for v in succs:  # 加入序
        inflow[v] += share0

    gap = 0.0
    for node in order:
        if node == source:
            continue  # 源点在可达子图入度为 0，不会收到流入
        q = inflow[node]
        if q <= 0.0:
            continue
        cur = balances[node]
        room = (cap - cur) if cap_finite else _INF
        if room < 0.0:
            room = 0.0
        if q <= room:
            balances[node] = cur + q  # 该节点全额接收
            continue
        # 触顶：补到上限，溢出继续沿下游链转移。
        if room > 0.0:
            balances[node] = cap
        overflow = q - room
        nxts = edges.get(node)
        if not nxts:
            gap += overflow  # 链尾仍无法容纳：记缺口，绝不静默丢失。
        else:
            share = overflow / len(nxts)
            for v in nxts:  # 加入序稳定
                inflow[v] += share
    return gap


class AggroTransfer:
    """仇恨链式转移器。

    Parameters
    ----------
    ratio:
        每次转移按转出方当前仇恨转出的比例，``0 < ratio <= 1``。
    cap:
        单节点仇恨上限，``cap > 0``；``math.inf`` 表示无上限。
    window:
        可选时间窗 ``(start, end)``（闭区间，边界可为 ``None`` 表示无界），
        也可用 :meth:`set_window` 稍后配置。
    """

    def __init__(self, ratio: Any, cap: Any, window: Optional[tuple] = None) -> None:
        # 校验先行：非法配置必须抛出可区分的异常，且不产生任何状态。
        r = _check_ratio(ratio)
        c = _check_cap(cap)

        ws = we = None
        inclusive = True
        if window is not None:
            if isinstance(window, dict):
                ws = window.get("start", window.get("from"))
                we = window.get("end", window.get("to"))
                inclusive = bool(window.get("inclusive", True))
            else:
                try:
                    ws, we = window[0], window[1]
                except (TypeError, IndexError, KeyError):
                    raise InvalidWindowError(
                        "window 必须是 (start, end) 二元组: %r" % (window,)
                    ) from None
            ws = _check_bound(ws, "window.start")
            we = _check_bound(we, "window.end")
            if ws is not None and we is not None and ws > we:
                raise InvalidWindowError("时间窗起点 %r 晚于终点 %r" % (ws, we))

        self._ratio = r
        self._cap = c
        self._state = _ChainState(r, c, ws, we, inclusive)

    # ------------------------------------------------------------------ 属性
    def ratio(self) -> float:
        """返回转移比例（float）。"""
        return float(self._ratio)

    def cap(self) -> float:
        """返回单节点上限（float；inf 表示无上限）。"""
        return float(self._cap)

    @property
    def ratio_value(self) -> float:
        return float(self._ratio)

    @property
    def cap_value(self) -> float:
        return float(self._cap)

    # ------------------------------------------------------------ 时间窗配置
    def set_window(self, start: Any = None, end: Any = None,
                   *, inclusive: bool = True) -> "AggroTransfer":
        """配置允许转移的时间窗（闭区间；``None`` 表示该侧无界）。返回 self。"""
        ws = _check_bound(start, "start")
        we = _check_bound(end, "end")
        if ws is not None and we is not None and ws > we:
            raise InvalidWindowError("时间窗起点 %r 晚于终点 %r" % (ws, we))
        st = self._state
        st.window_start = _NEG_INF if ws is None else ws
        st.window_end = _INF if we is None else we
        st.window_inclusive = bool(inclusive)
        return self

    def open_window(self, start: Any = None, end: Any = None,
                    *, inclusive: bool = True) -> "AggroTransfer":
        """:meth:`set_window` 的别名。"""
        return self.set_window(start, end, inclusive=inclusive)

    def window(self) -> tuple:
        """返回当前时间窗 ``(start, end)``（无界侧为 ``-inf`` / ``inf``）。"""
        return self._state.window_tuple()

    def in_window(self, t: Any) -> bool:
        """时刻 ``t`` 是否在允许时间窗内。"""
        return self._state.in_window(_check_time(t))

    @property
    def rejections(self) -> list[dict]:
        """窗口外拒绝标记列表（副本）。"""
        return [dict(m) for m in self._state.rejections]

    @property
    def rejection_count(self) -> int:
        return len(self._state.rejections)

    @property
    def last_rejection(self) -> Optional[dict]:
        m = self._state.rejections[-1] if self._state.rejections else None
        return dict(m) if m is not None else None

    @property
    def cycle_marks(self) -> list[dict]:
        """成环拒绝标记列表（副本）。"""
        return [dict(m) for m in self._state.cycle_marks]

    @property
    def cycle_count(self) -> int:
        return len(self._state.cycle_marks)

    # ------------------------------------------------------------------ 链
    def link(self, a: Any, b: Any, *, strict: bool = False) -> bool:
        """建立链边 ``a -> b``。

        成功（含重复链接）返回 ``True``；会成环时默认拒绝、标记并返回
        ``False``；``strict=True`` 时抛 :class:`ChainCycleError`。
        """
        return self._state.add_edge(a, b, strict)

    def add_link(self, a: Any, b: Any) -> bool:
        """严格版 :meth:`link`：成环直接抛 :class:`ChainCycleError`。"""
        return self._state.add_edge(a, b, True)

    def connect(self, a: Any, b: Any) -> bool:
        """:meth:`add_link` 的别名。"""
        return self.add_link(a, b)

    def chain(self, a: Any) -> list:
        """返回从 ``a`` 出发沿链稳定可达的节点序列（含 ``a``）。"""
        return self._state.chain_path(a)

    def path(self, a: Any) -> list:
        """:meth:`chain` 的别名。"""
        return self.chain(a)

    def neighbors(self, a: Any) -> list:
        """返回 ``a`` 的直接相邻目标（按加入序，副本）。"""
        return list(self._state.edges.get(a, ()))

    def edges(self) -> dict:
        """返回实际链边映射的深拷贝 ``{source: [successors...]}``（无出边的节点不出现）。"""
        return {k: list(v) for k, v in self._state.edges.items() if v}

    # ------------------------------------------------------------------ 仇恨
    def add(self, name: Any, amount: Any) -> float:
        """给节点 ``name`` 累加 ``amount`` 仇恨；返回本次加入的量（float）。

        负量 / NaN / 非数值抛 :class:`InvalidAmountError`。
        """
        x = _check_amount(amount)
        st = self._state
        st.ensure_node(name)
        st.balances[name] = st.balances.get(name, 0.0) + x
        return x

    def balance(self, name: Any) -> float:
        """返回节点当前仇恨量（float；未知节点为 0.0）。"""
        return float(self._state.balances.get(name, 0.0))

    def balances(self) -> dict:
        """返回全部节点当前仇恨快照（按加入序）。"""
        return _snapshot(self._state)

    def total(self) -> float:
        """返回当前仇恨总量（``math.fsum`` 收口）。"""
        return math.fsum(self._state.balances.values())

    def reset(self) -> "AggroTransfer":
        """清空链状态与标记（保留 ratio/cap/窗口配置）。"""
        st = self._state
        st.node_order.clear()
        st.edges.clear()
        st.balances.clear()
        st.rejections.clear()
        st.cycle_marks.clear()
        st.topo_cache.clear()
        st.graph_version += 1
        st.transfer_count = 0
        st.link_count = 0
        st.last_result = None
        st.last_gap = 0.0
        st.last_moved = 0.0
        return self

    # ---------------------------------------------------------------- 转移
    def transfer(self, a: Any, t: Any = 0.0) -> dict:
        """在时刻 ``t`` 执行从节点 ``a`` 出发的链式仇恨转移。

        返回转移后全量仇恨快照 ``{节点: 仇恨}``（按加入序）。窗口外拒绝
        （标记 + 抛 :class:`WindowClosedError`）；链环在链接阶段已被拒绝。
        """
        # 时间戳快路径校验（热路径避免多层辅助调用）。
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise InvalidTimeError(t)
        ts = float(t)
        if not math.isfinite(ts):
            raise InvalidTimeError(t)
        st = self._state

        # 1) 时间窗：拒绝且标记，且不产生任何状态变更。
        if st.window_inclusive:
            in_window = st.window_start <= ts <= st.window_end
        else:
            in_window = st.window_start < ts < st.window_end
        if not in_window:
            marker = {
                "source": a,
                "time": ts,
                "reason": "outside_window",
                "window": st.window_tuple(),
                "accepted": False,
            }
            st.rejections.append(marker)
            raise WindowClosedError(ts, st.window_tuple(), dict(marker))

        st.transfer_count += 1
        st.ensure_node(a)
        balances = st.balances
        before_total = math.fsum(balances.values())
        src_before = balances[a]

        # 2) 按比例转出；转出方余量若超 cap，超出部分一并沿链排出。
        moved = self._ratio * src_before
        retained = src_before - moved
        cap = st.cap
        if math.isfinite(cap) and retained > cap:
            moved += retained - cap
            retained = cap
        balances[a] = retained

        # 3) 沿链级联分配（含上限溢出继续转移）。
        cascade_gap = _route_cascade(st, a, moved)

        # 4) 浮点残差收口：容量充足时把舍入残差补到尚有余量的节点，
        #    保证总量守恒误差 <= 1e-12；容量耗尽时缺口由总量差统一定义。
        after_total = math.fsum(balances.values())
        residual = before_total - after_total - cascade_gap
        if residual != 0.0:
            self._settle_residual(st, residual)

        snapshot = _snapshot(st)
        final_total = math.fsum(snapshot.values())
        gap = max(0.0, before_total - final_total)
        st.last_gap = gap
        st.last_moved = moved
        st.last_result = {
            "source": a,
            "time": ts,
            "moved": float(moved),
            "gap": float(gap),
            "cascade_gap": float(cascade_gap),
            "total_after": final_total,
        }
        return snapshot

    def transfer_with_report(self, a: Any, t: Any = 0.0) -> dict:
        """同 :meth:`transfer`，额外返回 ``{"balances": ..., "report": ...}``。"""
        snap = self.transfer(a, t)
        return {"balances": dict(snap), "report": dict(self._state.last_result)}

    @property
    def last_report(self) -> Optional[dict]:
        """最近一次转移的详细报告（含 moved/gap/total_after）。"""
        return dict(self._state.last_result) if self._state.last_result else None

    @property
    def transfer_count(self) -> int:
        return self._state.transfer_count

    @property
    def last_gap(self) -> float:
        """最近一次转移因链容量不足未能落位的缺口量。"""
        return float(self._state.last_gap)

    def _settle_residual(self, st: _ChainState, residual: float) -> None:
        """把总守恒的浮点舍入残差补/扣到有真实余量的节点（加入序稳定选择）。

        只在目标节点确有空间时调整，避免把恰好落在 cap 上的节点扰动越限；
        未收口的残差为 1e-13 量级，远小于 1e-12 的守恒容差。
        """
        if residual > 0.0:
            for name in st.node_order:
                cur = st.balances.get(name, 0.0)
                room = st.cap - cur if math.isfinite(st.cap) else _INF
                if room >= residual:
                    st.balances[name] = cur + residual
                    return
        else:
            need = -residual
            for name in reversed(st.node_order):
                cur = st.balances.get(name, 0.0)
                if cur >= need:
                    st.balances[name] = cur - need
                    return

    # ------------------------------------------------------------------ 杂项
    def stats(self) -> dict:
        """返回运行统计（节点数/边数/转移数/拒绝数/环标记数/缺口/总量）。"""
        st = self._state
        return {
            "ratio": float(self._ratio),
            "cap": float(self._cap) if math.isfinite(self._cap) else None,
            "window": st.window_tuple(),
            "nodes": len(st.node_order),
            "links": st.link_count,
            "transfers": st.transfer_count,
            "rejections": len(st.rejections),
            "cycle_marks": len(st.cycle_marks),
            "last_gap": float(st.last_gap),
            "total": math.fsum(st.balances.values()),
        }

    def __repr__(self) -> str:
        return (
            "AggroTransfer(ratio=%r, cap=%r, nodes=%d, links=%d, transfers=%d)"
            % (self._ratio, self._cap, len(self._state.node_order),
               self._state.link_count, self._state.transfer_count)
        )


# 便于 ``from aggrotransfer.core import AggroChain`` 之类的习惯导入。
AggroChain = AggroTransfer
