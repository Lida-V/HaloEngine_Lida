# Copyright (c) 2026 Lida
"""CUDAで状態を保持。描画には8bit密度、火の粉にはその位置の流速だけを返す。"""
from .sim import Gas


class CudaGas(Gas):
    def __init__(self,q):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("CUDA版PyTorchが必要です。--fluid cpu も使えます") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDAが使えません。--fluid cpu で再生できます")
        super().__init__(q)
        self.xp = torch
        for name in ("grid","local","edge","inv"):
            setattr(self,name,torch.as_tensor(getattr(self,name),device="cuda"))
        self.state = torch.zeros((4,*self.d.shape),device="cuda",dtype=torch.float32)
        self.v,self.d = self.state[:3],self.state[3]

    def clear(self):
        self.state.zero_()
        self.pulses.clear()

    def _read(self,data,xyz):
        # 格子のメモリ順はXYZ、grid_sampleの最内軸はX。
        return self.xp.nn.functional.grid_sample(
            data[None],xyz.flip(-1)[None],align_corners=True,padding_mode="zeros")[0]

    def advect(self,dt):
        pos = (self.grid-self.v*(dt/self.dx))/self.center-1
        self.state.copy_(self._read(self.state,pos.movedim(0,-1))*self.edge)

    def project(self):
        xp = self.xp
        div = sum(v-xp.roll(v,1,i) for i,v in enumerate(self.v))
        p = xp.fft.irfftn(xp.fft.rfftn(div)*self.inv,s=self.d.shape,dim=(0,1,2))
        for i in range(3):
            self.v[i] -= xp.roll(p,-1,i)-p

    def sample(self,points):
        xyz = self.xp.as_tensor((points-self.o)/(self.dx*self.center),
                                device="cuda",dtype=self.state.dtype)
        v = self._read(self.v,xyz[None,None])[:,0,0].T
        return v.masked_fill((xyz.abs()>1).any(-1,keepdim=True),0).cpu().numpy()

    def pixels(self):
        return self.d.clamp(0,1).mul(255).round().byte().cpu().numpy()
