"""歩行時の少数点の垂直光線。通常の Tree と同じ ht_ray・倍精度・距離上限を使用。"""
import numpy as np
from ..core.geom import dll, ptr, Tree

_DOWN = np.tile([0.,0.,-1.],(128,1))


def down(tree, x, y):
    n = x.size
    origins = np.empty((n,3))
    origins[:,0], origins[:,1], origins[:,2] = x.ravel(), y.ravel(), 1000.
    if n > len(_DOWN) or not n or type(tree) is not Tree:
        return tree.ray(origins, [0.,0.,-1.])
    distance = np.empty(n)
    ids = np.empty(n,np.int32)
    dll().ht_ray(tree.h,n,ptr(origins),ptr(_DOWN),1.e9,ptr(distance),ptr(ids))
    return distance,ids
