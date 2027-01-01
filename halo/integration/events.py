"""EI02 世界座標の120 Hz記録と、VS04を利用した宛先別の一度だけの送信。"""
from copy import deepcopy
from graphlib import CycleError, TopologicalSorter
from math import hypot, isfinite

from ..control.events import Effect, EffectKey, EventBus
from ..control.runtime import TICK_HZ

COMMON = set("v tick fraction source seq kind seed".split())
CONTACT = set("a b point_m normal impulse_Ns".split())
FIELDS = {**{"contact."+k: CONTACT for k in ("begin","stay","end")},
          "emit": {"layer","point_m","count"}, "weather": {"wind_mps","coverage"}}


def number(x, key):
    if type(x) not in (int,float) or abs(x) > 1e100 or not isfinite(x):
        raise ValueError(f"{key}: 有限数が必要です")
    return x


def identifier(v):
    if not isinstance(v,str) or not v.strip():
        raise ValueError(f"IDが空か不正です {v!r}")
    return v


def check_children(graph):
    if not isinstance(graph,dict):
        raise ValueError("子粒子の対応表が必要です")
    order = TopologicalSorter()
    for parent, children in graph.items():
        order.add(identifier(parent))
        if not isinstance(children,list):
            raise ValueError(f"{parent}: 子IDの配列が必要です")
        for child in children:
            if identifier(child) not in graph:
                raise ValueError(f"{parent}: 未登録の子 {child}")
            order.add(child,parent)
    try:
        return tuple(order.static_order())
    except CycleError as e:
        raise ValueError(f"子粒子の循環 {e.args[1]}") from e


def validate(row, ids):
    if not isinstance(row,dict) or not isinstance(row.get("kind"),str) or row["kind"] not in FIELDS:
        raise ValueError("未定義のkind")
    diff = set(row) ^ (COMMON | FIELDS[row["kind"]])
    if diff:
        raise ValueError(f"{row['kind']}: 項目の過不足 {diff}")
    for key in ("v","tick","seq","seed","count"):
        if key in row and (type(row[key]) is not int or not 0<=row[key]<2**63):
            raise ValueError(f"{key}: 非負の整数が必要です")
    if row["v"]!=1 or not 0<=number(row["fraction"],"fraction")<1:
        raise ValueError("v=1、fractionは0以上1未満")
    for key in ("source","a","b","layer"):
        if key in row and identifier(row[key]) not in ids:
            raise ValueError(f"{key}: 未登録のID {row[key]}")
    for key in ("point_m","normal","wind_mps"):
        if key in row:
            v = row[key]
            if not isinstance(v,list) or len(v)!=3:
                raise ValueError(f"{key}: 3要素の配列が必要です")
            for x in v:
                number(x,key)
    if "normal" in row:
        if row["a"]==row["b"] or abs(hypot(*row["normal"])-1)>1e-6:
            raise ValueError("接触相手または単位法線が不正です")
        if number(row["impulse_Ns"],"impulse_Ns")<0:
            raise ValueError("負の力積")
    if "coverage" in row and not 0<=number(row["coverage"],"coverage")<=1:
        raise ValueError("coverageは0〜1")
    if row.get("count")==0:
        raise ValueError("放出数は正の整数")
    return EffectKey(0,row["tick"],row["source"],row["seq"])


def sort_key(row):
    return tuple(row[k] for k in ("tick","fraction","source","seq"))


class Timeline:
    """同一時刻の全入力を揃えてから進める。遅延した新規入力は拒否。"""
    def __init__(self, ids, channels=("particles","audio")):
        self.ids = frozenset(identifier(x) for x in ids)
        self.buses = {identifier(c):EventBus() for c in channels}
        if not self.buses:
            raise ValueError("宛先が必要です")
        self.records = {}
        self.pending = {}
        self.tick = -1

    def insert(self, rows):
        batch = {}
        for row in rows:
            key = validate(row,self.ids)
            old = self.records.get(key, batch.get(key))
            if old is not None:
                if old != row:
                    raise ValueError(f"同じキーで内容が異なります {key}")
                continue
            if key.tick <= self.tick:
                raise ValueError(f"処理済みの刻み {key.tick}")
            batch[key] = deepcopy(row)
        self.records.update(batch)
        self.pending.update(batch)

    def advance(self, tick, sinks):
        if type(tick) is not int or tick<0 or tick<self.tick or sinks.keys()!=self.buses.keys():
            raise ValueError("刻みまたは送信先が不正です")
        ready = sorted(((k,r) for k,r in self.pending.items() if k.tick<=tick),
                       key=lambda item:sort_key(item[1]))
        self.tick = tick
        for key,row in ready:
            for name,bus in self.buses.items():
                bus.dispatch_effect(Effect(key,row["kind"],deepcopy(row)), sinks[name])
            del self.pending[key]

    def snapshot(self):
        return dict(hz=TICK_HZ, tick=self.tick, ids=sorted(self.ids),
                    rows=sorted(deepcopy(list(self.records.values())),key=sort_key),
                    sent={name:[k.to_list() for k in sorted(bus.sent_keys,key=lambda k:k.to_tuple())]
                          for name,bus in self.buses.items()})

    @classmethod
    def restore(cls, data):
        if data["hz"]!=TICK_HZ or type(data["tick"]) is not int or data["tick"]< -1:
            raise ValueError("保存した時刻が不正です")
        result = cls(data["ids"],data["sent"])
        result.insert(data["rows"])
        result.tick = data["tick"]
        for name,keys in data["sent"].items():
            bus = result.buses[name]
            for raw in keys:
                key = EffectKey.from_list(raw)
                if key not in result.records or key.tick>result.tick or bus.is_sent(key):
                    raise ValueError("不正な送信履歴")
                bus.sent_keys.add(key)
        result.pending = {k:v for k,v in result.records.items()
                          if not all(b.is_sent(k) for b in result.buses.values())}
        return result
