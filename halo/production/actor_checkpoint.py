"""人物の姿勢・揺れが確定した時点で追加指示を確認する。"""
from copy import deepcopy
from pathlib import Path

from ..motion_studio import design
from . import recovery
from .compound import Hold
from .dialogue_update import verify


class MotionUpdates:
    """数値の保存・再利用は従来の処理に任せ、保存できない場合も中止を受け付ける。"""
    def __init__(self,steps,checkpoint,job,report,source,data):
        self.steps = steps
        self.checkpoint = checkpoint
        self.job = job
        self.report = report
        self.source = source
        self.data = data
        self.folder = Path(report["folder"])
        self.project = Path(report["model"])
        self.model = self.project.read_bytes()
        self.completed = ()

    def step(self,kind,stage,body,frames,solve,heading=None):
        if self.steps is None:
            motion = solve()
        else:
            motion = self.steps.step(kind,stage,body,frames,solve,heading)
        self.completed += (kind,)
        self.poll()
        return motion

    def poll(self):
        from .actor import inputs
        path = self.folder/"plan.json"
        pending = dict(self.job,interrupted="awaiting_update")
        waiting = False
        try:
            # 返答を待っている間に処理が落ちても、未確認の指示で再開しない。
            recovery.replace_plan(path,self.job,pending)
            waiting = True
            try:
                preview = self.checkpoint(deepcopy(self.job),self.completed)
            finally:
                # 別版に進む場合にも project.json 以外の副ファイルを照合する。
                if inputs(self.source)!=self.data:
                    raise Hold("source_changed","追加指示の確認中に元作品が変わりました。")
                if (inputs(self.folder/"original/project.json")!=self.data
                        or inputs(self.project)!={**self.data,"project.json":self.model}
                        or design.read(path)!=pending
                        or design.read(self.folder/"studio/plan.json")!=design.inputs(self.project,self.job["studio"])):
                    raise Hold("plan_changed","追加指示の確認中に人物の作業用データまたは工程表が変わりました。")
            # 指示を変えるときはホストが別版を作る。この版で別の動作へ切り替えない。
            verify(self.job,preview["plan"])
            recovery.replace_plan(path,pending,self.job)
        except Exception as exc:
            code = exc.code if isinstance(exc,Hold) else "unavailable"
            self.report.update(interrupted=code,completed=list(self.completed))
            if self.steps is not None:
                self.report["recovery"] = self.steps.info
            if waiting:
                recovery.replace_plan(path,pending,dict(self.job,interrupted=code))
            raise ValueError(str(exc) or "追加指示を確認できませんでした。") from exc
