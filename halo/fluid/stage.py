"""既存の人物と背景を維持したまま、水面・泡だけを更新する。"""
import numpy as np
from ..core.geom import make
from ..core.render import normals
from ..stage import Stage


class Layer:
    def __init__(self, river):
        self.river = river
        self.slots = {}

    def draw(self, renderer, seconds):
        # 面の接続は固定し、面ごとに頂点を展開。末尾は面積ゼロ。
        active = set()
        count = 32768
        for part in self.river.parts(seconds):
            n = normals(part.V,part.T,None)
            for start in range(0,len(part.T),count):
                name = f"flip.{part.name}.{start}"
                active.add(name)
                if name not in self.slots:
                    self.slots[name] = make(name,np.zeros((count*3,3)),
                                            np.arange(count*3).reshape(-1,3),
                                            part.mats,orient=False)
                slot = self.slots[name]
                ids = part.T[start:start+count].ravel()
                slot.V[:len(ids)] = part.V[ids]
                slot.V[len(ids):] = slot.V[0]
                smooth = np.empty_like(slot.V)
                smooth[:len(ids)] = n[ids]
                smooth[len(ids):] = [0.,0.,1.]
                if name not in renderer.mesh:
                    renderer.add(slot,skip_weld=True)
                renderer.add(slot,skip_weld=True,N=smooth)
                renderer.show(name,True)
        for name in self.slots.keys()-active:
            if name in renderer.mesh:
                renderer.show(name,False)


class RiverStage(Stage):
    """Stage と同じ引数に river=River(保存先) を追加する。"""
    def __init__(self,*args,river=None,**kwargs):
        self.river_layer = Layer(river)
        super().__init__(*args,**kwargs)

    def _render_picture(self,P,f,size,look,read):
        if self.river_layer.river is not None:
            self.river_layer.draw(self.R,f/P.fps)
        return super()._render_picture(P,f,size,look,read)
