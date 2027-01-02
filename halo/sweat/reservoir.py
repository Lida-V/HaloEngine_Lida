# Copyright (c) 2027 Lida
"""全身の布水分を衣装へ写す。投影先は初回の静止した接触分布で固定する。"""
import numpy as np


class Reservoir:
    def __init__(self):
        self.entries = []
        self.limit = np.zeros(17)
        self.previous = np.zeros(17)
        self.added = self.released = 0.

    def register(self,cloth,region,proximity):
        capacity = 2*cloth.cap*proximity
        self.entries.append((cloth,region,capacity))
        self.limit += np.bincount(region,capacity,17)

    def project(self,values):
        """肌から布へ直接移った水も数え、増分を二重に与えない。単位kg。"""
        target = np.minimum(self.limit,np.maximum(0.,values))
        delta = target-self.previous
        self.previous = target.copy()
        if not np.any(delta): return
        available = np.zeros(17)
        for cloth,region,_ in self.entries:
            available += np.bincount(region,cloth.kg.sum(0),17)
        rise = np.minimum(delta,target-available).clip(0)
        fill = rise/np.maximum(self.limit,1.e-20)
        drain = np.minimum(1.,(-delta).clip(0)/np.maximum(available,1.e-20))
        for cloth,region,capacity in self.entries:
            kg = cloth.kg
            outflow = kg*drain[region]
            kg -= outflow
            self.released += outflow.sum()
            amount = capacity*fill[region]
            room = np.maximum(0,cloth.cap-kg)
            total = room.sum(0)
            incoming = room*(np.minimum(amount,total)/np.maximum(total,1.e-20))
            kg += incoming
            self.added += incoming.sum()
