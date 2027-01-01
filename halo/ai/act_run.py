# Copyright (c) 2026 Lida
"""Kimodo の専用環境の中で動く側。エンジンの Python とは別の環境なので、halo は読み込まない。

    <Kimodo の python> -I act_run.py 仕事.json

仕事：root（環境のフォルダ）・texts・frames・seeds・steps・constraints・memo（文章の控えの置き場）・out（結果の置き場）・device（省くと、GPU があれば GPU）
標準出力へ1行ずつ JSON で知らせ、最後に {"done": …} を出す。結果は out/<seed>.npz（30関節の世界の回転、腰の位置、接地）。

公式の実装（nv-tlabs/kimodo、Apache-2.0）をそのまま使い、書き換えない。足りない2か所だけ、読み込んだ後で補う：
  ・Transformers 5.1 では、文章を読む部分の「前後どちらも見る」設定が効かない
  ・区間ごとに切った置き場所の指定が空になると止まる"""
import contextlib, hashlib, json, os, sys, time
from pathlib import Path
VERSION = "llm2vec-1"      # 文章の読み方を変えたら上げる（控えが作り直される）


def say(**k): print(json.dumps(k, ensure_ascii=False), file=OUT, flush=True)


def setup(root):
    """通信を切り、この環境の中のファイルだけを使う。ほかのログイン情報は読ませない"""
    if "huggingface_hub" in sys.modules: raise RuntimeError("通信を切る前に部品が読み込まれています")
    hub = root / "hf-cache/hub"
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_CACHE", "HUGGINGFACE_CACHE_DIR", "TEXT_ENCODERS_DIR", "TEXT_ENCODER_DEVICE"): os.environ.pop(k, None)
    os.environ |= dict(HF_HOME=str(root / "hf-cache"), HF_HUB_CACHE=str(hub), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", CHECKPOINT_DIR=str(root / "models"), TEXT_ENCODER_MODE="local", TOKENIZERS_PARALLELISM="false", TQDM_DISABLE="1"); sys.path.insert(0, str(root / "source"))


def both_ways():
    """文章を読む部分が、前だけでなく後ろの語も見るようにする"""
    import torch
    from kimodo.model.llm2vec.models import bidirectional_llama as b
    C = b.LlamaBiModel; base = C.__mro__[1]
    if "forward" in C.__dict__ or hasattr(base, "_update_causal_mask"): return False
    def forward(s, input_ids=None, attention_mask=None, inputs_embeds=None, **k):
        if attention_mask is None or attention_mask.ndim == 2:
            x = input_ids if inputs_embeds is None else inputs_embeds; n, l = x.shape[:2]; t = s.embed_tokens.weight.dtype if inputs_embeds is None else inputs_embeds.dtype; m = torch.zeros((n, 1, l, l), dtype=t, device=x.device)
            if attention_mask is not None: m.masked_fill_((attention_mask == 0).to(x.device)[:, None, None, :], torch.finfo(t).min)
            attention_mask = m
        return base.forward(s, input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **k)
    C.forward = forward; return True


def empty_ok():
    from kimodo.motion_rep.conditioning import ConditionWriters as C
    old = C.gather
    def gather(s, name, *a, **k):
        if name in s.index_dict and s.index_dict[name] and not sum(len(x) for x in s.index_dict[name]): return None
        return old(s, name, *a, **k)
    C.gather = gather


def key(text): return hashlib.sha256(f"{VERSION}\n{text}".encode()).hexdigest()[:24]


def read(texts, memo):
    """文章 → 数の並び。1度読んだ文は控えから。控えが全部あれば、16GB のモデルは読み込まない"""
    import numpy as np
    memo.mkdir(parents=True, exist_ok=True); new = [t for t in dict.fromkeys(texts) if not (memo / f"{key(t)}.npy").is_file()]
    if new:
        say(step=f"文章を読むモデルを読み込んでいます（約16GB。新しい文 {len(new)}つ）"); both_ways()
        from kimodo.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder
        from kimodo.model.load_model import TEXT_ENCODER_PRESETS
        e = LLM2VecEncoder(**TEXT_ENCODER_PRESETS["llm2vec"]["kwargs"] | dict(device="cpu"))
        for t in new:
            v = e([t])[0].float().numpy()[0]
            if not np.isfinite(v).all(): raise RuntimeError(f"文章を読めませんでした：{t}")
            q = memo / f"{key(t)}.tmp.npy"; np.save(q, v); q.replace(memo / f"{key(t)}.npy")
        del e
    return {t: np.load(memo / f"{key(t)}.npy") for t in texts}


class Known:
    """読んだ文章を返すだけの代わり"""
    def __init__(s, V, device): s.V, s.device = V, device
    def __call__(s, texts): import numpy as np, torch; one = isinstance(texts, str); x = torch.tensor(np.stack([s.V[t] for t in ([texts] if one else texts)]), device=s.device); return (x[0], 1) if one else (x, [1] * len(x))
    def to(s, *a): return s
    def eval(s): return s


def main(job):
    root, out = Path(job["root"]), Path(job["out"]); setup(root); t0 = time.time(); V = read(job["texts"], Path(job["memo"])); t1 = time.time()
    import numpy as np, torch
    from kimodo.constraints import load_constraints_lst
    from kimodo.model.load_model import load_model
    from kimodo.tools import seed_everything
    dev = job.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu"); say(step=f"動きを作るモデルを読み込んでいます（{'GPU' if dev.startswith('cuda') else 'CPU'}）"); empty_ok(); m = load_model("kimodo-soma-rp-v1.2", device=dev, text_encoder=Known(V, dev)); C = load_constraints_lst(job["constraints"], m.skeleton) if job["constraints"] else []; t2 = time.time(); names = m.skeleton.bone_order_names; out.mkdir(parents=True, exist_ok=True); made = []
    for n, s in enumerate(job["seeds"]):
        say(step=f"動きを作っています {n + 1}/{len(job['seeds'])}（seed {s}）"); seed_everything(s); r = m(job["texts"], job["frames"], job["steps"], constraint_lst=C, num_samples=1, multi_prompt=True, post_processing=False, return_numpy=True, progress_bar=lambda x: x); wide = r["global_rot_mats"].shape[2] == 77; pick = m.skeleton.get_skel_slice(m.skeleton.somaskel77) if wide else list(range(30)); c = r["foot_contacts"][0]; c = c[:, [0, 1, 3, 4]] if c.shape[1] == 6 else c; f = out / f"{s}.npz"; q = out / f"{s}.tmp.npz"
        np.savez_compressed(q, rot=r["global_rot_mats"][0][:, pick].astype(np.float32), at=r["posed_joints"][0][:, pick].astype(np.float32), touch=c.astype(bool), names=names); q.replace(f); made.append(str(f))
    say(done=dict(files=made, fps=float(m.fps), device=dev, 秒=dict(文章=round(t1 - t0, 1), 読み込み=round(t2 - t1, 1), 生成=round(time.time() - t2, 1)), vram_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.startswith("cuda") else 0))


if __name__ == "__main__":
    OUT = os.fdopen(os.dup(1), "w", encoding="utf8")
    with contextlib.redirect_stdout(sys.stderr): main(json.loads(Path(sys.argv[1]).read_text("utf8")))
