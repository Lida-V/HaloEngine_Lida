# Copyright (c) 2026 Lida
"""Python のファイルを、関数・クラス・定数・import の単位に分けて、中身の印を付ける。stages.py が「どのコードが変わったか」を見るのに使う。

    a = read(text)            # {単位: [印, 使っている名前, 中の import, 種類]}
    need = reach({("halo/edit.py", "parts_file")}, look)      # 動いた関数から、使っている定数・クラス・import をたどる

単位の書き方：関数は "名前"、メソッドは "クラス.名前"、クラスの本体は "クラス"、定数は "=名前"、import は "import:名前"、残りの文は ""。
注記・説明文・行の位置は印に入らないので、書き直しても同じ物とみなす。"""
import ast, hashlib, json

VERSION = 2     # 分け方を変えたら増やす
ALL = "*"       # ファイル全体（単位を決められないとき）


def _mark(*nodes):
    h = hashlib.blake2b(digest_size=9)
    for q in nodes: h.update((q if isinstance(q, str) else ast.dump(q)).encode())
    return h.hexdigest()


def _strip(q):
    """説明文を外す"""
    b = q.body
    if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str): q.body = b[1:] or [ast.Pass()]
    return q


def _use(*nodes):
    """使っている名前と、中で読み込む物 [[点の数, モジュール, 元の名前, ここでの名前]]"""
    names, L = set(), []
    for q in nodes:
        for x in ast.walk(q):
            if isinstance(x, ast.Name): names.add(x.id)
            elif isinstance(x, ast.Attribute): names.add(x.attr)
            elif isinstance(x, (ast.ImportFrom, ast.Import)): L += _import(x)
    return sorted(names), L


def _import(q):
    if isinstance(q, ast.ImportFrom): return [[q.level, q.module or "", a.name, a.asname or a.name] for a in q.names]
    return [[0, a.name if a.asname else a.name.split(".")[0], "", a.asname or a.name.split(".")[0]] for a in q.names]


def read(text):
    out, rest = {}, []
    def put(k, kind, *nodes):
        n, L = _use(*nodes); old = out.get(k); m = _mark(*nodes)
        out[k] = [m, n, L, kind] if old is None else [_mark(old[0], m), sorted({*old[1], *n}), old[2] + L, kind]       # 同じ名前を2度決めている
    fn = (ast.FunctionDef, ast.AsyncFunctionDef)
    for q in ast.parse(text).body:
        if isinstance(q, fn): put(q.name, "f", _strip(q))
        elif isinstance(q, ast.ClassDef):
            _strip(q); M = [x for x in q.body if isinstance(x, fn)]
            for x in M: put(f"{q.name}.{x.name}", "f", _strip(x))
            names = sorted(x.name for x in M); q.body = [x for x in q.body if not isinstance(x, fn)]; put(q.name, "c", q); out[q.name][0] = _mark(out[q.name][0], *names)      # 動作を足すと、親の動作を上書きすることがある
        elif isinstance(q, (ast.Import, ast.ImportFrom)):
            for x in _import(q): out[f"import:{x[3]}" if x[2] != "*" else f"import:*{x[0]}{x[1]}"] = [_mark(json.dumps(x)), [], [x], "i"]
        elif isinstance(q, (ast.Assign, ast.AnnAssign)) and (T := _targets(q)):
            for n in T: put("=" + n, "=", q)
        else:
            if isinstance(q, ast.Expr) and isinstance(q.value, ast.Constant): continue
            rest.append(q)
    n, L = _use(*rest); out[""] = [_mark(*rest), n, L, ""]; out[ALL] = [_mark(text), [], [], ""]; return out


def _targets(q):
    L = q.targets if isinstance(q, ast.Assign) else [q.target]; out = []
    for x in L:
        for y in x.elts if isinstance(x, (ast.Tuple, ast.List)) else [x]:
            if not isinstance(y, ast.Name): return []       # 表の中身を後から足す文などは、残りの文として扱う
            out.append(y.id)
    return out


def unit(qualname, have):
    """動いたコードの名前（co_qualname）→ 単位"""
    n = qualname.split(".<locals>")[0]
    return n if n in have else ALL


def target(file, dots, module, name, exists):
    """import の行き先 → [(ファイル, 元の名前)]。元の名前が "" なら、モジュールそのもの"""
    here = file.split("/")[:-1]; top = here[:len(here) - dots + 1] if dots else []; mod = [*top, *(x for x in module.split(".") if x)]
    if not mod or mod[0] != "halo": return []
    out = []
    if name and name != "*":
        for x in ("/".join([*mod, name]) + ".py", "/".join([*mod, name]) + "/__init__.py"):
            if exists(x): out.append((x, "")); break
        if out: return out
    for x in ("/".join(mod) + ".py", "/".join(mod) + "/__init__.py"):
        if exists(x): return [(x, "" if not name else name)]
    return out


def reach(start, look, exists):
    """動いた単位から、結果に関わる物をたどる → {(ファイル, 単位)}。look(ファイル) は read の結果か None"""
    seen, todo = set(), list(start)
    def add(f, u):
        if (f, u) not in seen: todo.append((f, u))
    def value(f, n):      # 定数とクラスだけ。関数は、動いたときに数える
        a = look(f)
        if a is None: return
        if "=" + n in a: add(f, "=" + n)
        elif _is_class(a, n): add(f, n)
        elif "import:" + n in a: add(f, "import:" + n); [value(g, o) for q in a["import:" + n][2] for g, o in target(f, q[0], q[1], q[2], exists) if o]
    while todo:
        f, u = todo.pop()
        if (f, u) in seen: continue
        seen.add((f, u)); a = look(f)
        if a is None or u == ALL or u not in a: continue
        if "." in u: add(f, u.split(".")[0])
        add(f, ""); _, names, inner, _ = a[u]; N = set(names); stars = [k for k in a if k.startswith("import:*")]
        L = [(q, None) for q in inner]
        for n in names:
            if "=" + n in a or _is_class(a, n): value(f, n)
            elif "import:" + n in a and not u.startswith("import:"): add(f, "import:" + n); L += [(q, None) for q in a["import:" + n][2]]
            else:
                for k in stars:
                    for q in a[k][2]:
                        for g, _ in target(f, q[0], q[1], "", exists): add(f, k) if look(g) and ("=" + n in look(g) or _is_class(look(g), n)) else None; value(g, n)
        for q, _ in L:
            for g, o in target(f, q[0], q[1], q[2], exists):
                if o == "*": [value(g, n) for n in N]
                elif o: value(g, o)
                else: [value(g, n) for n in N]       # モジュールを読み込んで、その定数を使う（data.RULES など）
    return seen


def _is_class(a, n): return n in a and a[n][3] == "c"
