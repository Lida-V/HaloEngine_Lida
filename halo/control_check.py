"""VS09 作品のgameを従来と新しい制御で再生し、最初に異なる刻みを返す。描画なし。"""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np

from . import game
from .control import QuestSession, TICK_HZ


def state(r, events):
    return dict(events=list(events), state=r.state, life=int(r.life), got=int(r.got),
                beaten=int(r.beaten), items=[bool(x['on']) for x in r.items],
                foes=[(bool(x['on']), x['p'].tolist()) for x in r.foes],
                talk=r.talk_text(), history=list(r.talk_log), notice=(r.notice or {}).get('text'),
                portal=(r.next_stage or {}).get('target'), rng=r.rng.bit_generator.state)


def run(spec, inputs, backend, resume=None):
    if backend not in ('legacy','quest') or (resume is not None and backend != 'quest'):
        raise ValueError('再開にはquestを選択してください')
    q = QuestSession(spec) if backend == 'quest' else None
    r = q.rules if q else game.Rules(game.check(spec))
    trace, elapsed, effects = [], [], []
    for i,row in enumerate(inputs):
        if i == resume:
            saved = json.loads(json.dumps(q.snapshot(), allow_nan=False))
            q = QuestSession(spec)
            q.restore(saved)
            r = q.rules
        if not isinstance(row,dict) or set(row)-{'pos','falling','interact'}:
            raise ValueError(f'入力[{i}] の項目は pos、falling、interact')
        flags = {k:row.get(k,False) for k in ('falling','interact')}
        if any(type(x) is not bool for x in flags.values()):
            raise ValueError(f'入力[{i}] の操作は真偽値です')
        pos = np.asarray(row.get('pos'),float)
        if pos.shape != (2,) or not np.isfinite(pos).all():
            raise ValueError(f'入力[{i}].pos は有限な2成分です')
        start = perf_counter_ns()
        if q:
            events = q.step(pos, sink=effects.append, **flags)['events']
        else:
            events = r.step(pos, 1/TICK_HZ, **flags)
        elapsed.append((perf_counter_ns()-start)/1e6)
        trace.append(state(r, events))
    if not trace or (resume is not None and not 0 <= resume < len(trace)):
        raise ValueError('入力列または再開位置が不正です')
    return trace, [e.to_dict() for e in effects], dict(
        median_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed,95)),
        max_ms=max(elapsed), over=sum(t>1000/TICK_HZ for t in elapsed))


def compare(spec, inputs):
    ref, _, old_ms = run(spec, inputs, 'legacy')
    new, effects, new_ms = run(spec, inputs, 'quest')
    restored, sent, _ = run(spec, inputs, 'quest',len(inputs)//2)
    back, _, _ = run(spec, inputs, 'legacy')
    diff = None
    for i,(a,b) in enumerate(zip(ref,new)):
        if a != b:
            diff = dict(tick=i+1, fields={k:[a[k],b[k]] for k in a if a[k]!=b[k]})
            break
    ok = diff is None and ref == back and new == restored and sent == effects
    return dict(ok=ok, os=platform.system(), ticks=len(inputs), first_difference=diff,
                resumed=new==restored, same_effects=sent==effects, reverted=ref==back,
                legacy=old_ms, quest=new_ms, events=[[i+1,x['events']] for i,x in enumerate(new) if x['events']],
                scope='game rules only', world_checked=False, display_checked=False, audio_checked=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path,help='作品フォルダまたはproject.json')
    parser.add_argument('inputs',type=Path,help='120Hzの入力配列JSON')
    args = parser.parse_args()
    path = args.project/'project.json' if args.project.is_dir() else args.project
    try:
        result = compare(json.loads(path.read_text('utf-8-sig'))['game'],
                         json.loads(args.inputs.read_text('utf-8-sig')))
    except (KeyError, OSError, ValueError, TypeError) as exc:
        result = dict(ok=False,error=str(exc))
    print(json.dumps(result,ensure_ascii=False))
    sys.exit(0 if result['ok'] else 1)
