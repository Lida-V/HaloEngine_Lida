"""Classify a height grid and emit deterministic world.items without editing the source."""
import argparse
import json
from pathlib import Path
import numpy as np


def classify(z, cell, sea):
    water = z <= sea
    wet = np.pad(water, 1)
    coast = ~water & (wet[1:-1,:-2] | wet[1:-1,2:] | wet[:-2,1:-1] | wet[2:,1:-1])
    steep = np.hypot(*np.gradient(z, cell)) >= .85
    # Priority is water, sand, cliff, then dry ground.
    return np.select([water, coast, steep], [0,1,2], default=3).astype(np.uint8)


def update(z, labels, edits, cell=1., sea=0.):
    """A slope or coast test reads only its four neighbours. Include another halo for input."""
    pending = {}
    for i,j,v in edits:
        if (type(i) is not int or type(j) is not int or not 0 <= i < z.shape[0]
                or not 0 <= j < z.shape[1] or not isinstance(v, (int,float,np.integer,np.floating)) or not np.isfinite(v)):
            raise ValueError("invalid height edit")
        pending[i,j] = v
    if not np.issubdtype(z.dtype,np.floating) or labels.shape != z.shape or min(z.shape)<2:
        raise ValueError("expected a float height grid and matching labels")
    tiles = {}
    for (i,j),v in pending.items():
        if z[i,j] == v:
            continue
        z[i,j] = v
        tiles.setdefault((i//32,j//32),[]).append((i,j))
    for points in tiles.values():
        rows,cols = zip(*points)
        top,left = max(0,min(rows)-1),max(0,min(cols)-1)
        end,right = min(z.shape[0],max(rows)+2),min(z.shape[1],max(cols)+2)
        a,b = max(0,top-1),max(0,left-1)
        block = classify(z[a:end+1,b:right+1],cell,sea)
        labels[top:end,left:right] = block[top-a:end-a,left-b:right-b]


def generate(heights, cell=1., sea=0., seed=1, protect=(), density=.25, edits=()):
    from ..world.items import check
    z = np.array(heights, dtype=float)
    if (z.ndim != 2 or min(z.shape) < 2 or not np.isfinite(z).all()
            or not 0 < cell <= 600 or not np.isfinite(sea) or not 0 <= density <= 1):
        raise ValueError("invalid height grid or scale")
    labels = classify(z,cell,sea)
    if edits:
        update(z,labels,edits,cell,sea)
    coast = labels == 1
    x = (np.arange(z.shape[1])-(z.shape[1]-1)*.5)*cell
    y = (np.arange(z.shape[0])-(z.shape[0]-1)*.5)*cell
    blocked = np.zeros_like(coast)
    for a,b,r in protect:
        if r < 0 or not np.isfinite([a,b,r]).all():
            raise ValueError("invalid exclusion circle")
        blocked |= (x-a)**2+(y[:,None]-b)**2 <= r*r
    rng = np.random.default_rng(seed)
    pick = (coast | (labels == 2)) & ~blocked & (rng.random(z.shape)<density)
    seeds = rng.integers(1,10000,z.shape)
    items, sources = [], []
    for i,j in zip(*np.nonzero(pick)):
        sand = coast[i,j]
        item = dict(type="rock", at=[float(x[j]),float(y[i])], seed=int(seeds[i,j]),
                    size=.18 if sand else 1.2, moss=0 if sand else .25,
                    color="#ceb38e" if sand else "#786e69")
        check(len(items),item)
        items.append(item)
        sources.append(dict(cell=[int(i),int(j)], rule="sand" if sand else "cliff"))
    paint = labels.copy()
    paint[blocked] = 3
    return dict(paint=dict(cell=cell,layers=paint.tolist()),legend=["water","sand","cliff","land"], layers=labels.tolist(),
                items=items, sources=sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid", type=Path)
    print(json.dumps(generate(**json.loads(p.parse_args().grid.read_text("utf-8-sig"))), indent=2))
