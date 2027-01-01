# Copyright (c) 2026 Lida
"""任意の OpenCL 1.2 GPU。ドライバのある端末だけで遅延ロードする。"""
import ctypes as c
from contextlib import ExitStack
import sys
import numpy as np

P, U, I, S, B = c.c_void_p, c.c_uint32, c.c_int32, c.c_size_t, c.c_uint64

# CSR の格納順に倍精度で加算する。固定点は両方のバッファに置き、反復中は転送しない。
SOURCE = b"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
__kernel void relax(__global const int *ptr, __global const int *col,
                    __global const double *val, __global const int *rows,
                    __global const double *deg, __global const double *step,
                    __global const double *src, __global double *dst, int blend) {
    int i = get_global_id(0), k = rows[i];
    double3 sum = (double3)(0.);
    for (int j=ptr[i]; j<ptr[i+1]; ++j)
        sum += val[j] * vload3(col[j], src);
    double3 x = vload3(k, src);
    double3 y = blend ? .5*x + .5*sum : x + step[i]*(sum/deg[i]-x);
    vstore3(y, k, dst);
}

// Sum in triangle column order. Parallel reductions change the result.
__kernel void areas(__global const double *x, __global const int *tri,
                    __global const int *ptr, __global const int *faces,
                    __global double *out) {
    int i = get_global_id(0);
    double3 n = (double3)(0.);
    for (int k=ptr[i]; k<ptr[i+1]; ++k) {
        int3 t = vload3(faces[k], tri);
        double3 p = vload3(t.x, x);
        double3 a = vload3(t.y, x)-p, b = vload3(t.z, x)-p;
        n += a.yzx*b.zxy - a.zxy*b.yzx;
    }
    vstore3(n, i, out);
}
"""


def check(code):
    if code: raise RuntimeError(f"OpenCL {code}")


def library():
    if sys.platform == "win32":
        d = c.WinDLL("OpenCL.dll", winmode=0x800)  # System32
    elif sys.platform == "darwin":
        d = c.CDLL("/System/Library/Frameworks/OpenCL.framework/OpenCL")
    else:
        d = c.CDLL("libOpenCL.so.1")
    def bind(name, result, *args):
        f = getattr(d, "cl" + name)
        f.restype, f.argtypes = result, args
    bind("GetPlatformIDs", I, U, P, P)
    bind("GetDeviceIDs", I, P, B, U, P, P)
    bind("GetDeviceInfo", I, P, U, S, P, P)
    bind("CreateContext", P, P, U, P, P, P, P)
    bind("CreateCommandQueue", P, P, P, B, P)
    bind("CreateProgramWithSource", P, P, U, P, P, P)
    bind("BuildProgram", I, P, U, P, c.c_char_p, P, P)
    bind("CreateKernel", P, P, c.c_char_p, P)
    bind("CreateBuffer", P, P, B, S, P, P)
    bind("SetKernelArg", I, P, U, S, P)
    bind("EnqueueNDRangeKernel", I, P, P, U, P, P, P, U, P, P)
    bind("EnqueueReadBuffer", I, P, P, U, S, S, P, U, P, P)
    bind("Finish", I, P)
    for obj in ("Context", "CommandQueue", "Program", "Kernel", "MemObject"):
        bind("Release" + obj, I, P)
    return d


def devices():
    d = library()
    count = U()
    check(d.clGetPlatformIDs(0, None, c.byref(count)))
    platforms = (P * count.value)()
    check(d.clGetPlatformIDs(count, platforms, None))
    for platform in platforms:
        if d.clGetDeviceIDs(platform, 4, 0, None, c.byref(count)) or not count.value: continue
        ids = (P * count.value)()
        if d.clGetDeviceIDs(platform, 4, count, ids, None): continue
        for device in ids:
            try:
                gpu = Device(d, device)
            except RuntimeError:
                continue
            if gpu.supported: yield gpu


class Device:
    def info(self, key):
        n = S()
        check(self.d.clGetDeviceInfo(self.id, key, 0, None, c.byref(n)))
        raw = c.create_string_buffer(n.value)
        check(self.d.clGetDeviceInfo(self.id, key, n, raw, None))
        return raw.raw

    def number(self, key):
        return int.from_bytes(self.info(key), sys.byteorder)

    def __init__(self, d, device):
        self.d, self.id, self.stack = d, P(device), ExitStack()
        self.name, self.driver, extensions = [
            self.info(k).rstrip(b"\0").decode("utf8", "replace") for k in (0x102B, 0x102D, 0x1030)]
        self.extensions = extensions.split()
        # 非正規化数・無限大とNaN・最近接丸めが使える倍精度のみ。
        self.supported = ("cl_khr_fp64" in self.extensions and (self.number(0x1032) & 7) == 7
                          and self.number(0x1027) and self.number(0x1028))
        self.total, self.single = self.number(0x101F), self.number(0x1010)
        self.shared = bool(self.number(0x1035))
        self.kernel = None

    def free(self):
        if "cl_amd_device_attribute_query" in self.extensions:
            try:
                return int.from_bytes(self.info(0x4039)[:c.sizeof(S)], sys.byteorder) * 1024
            except RuntimeError:
                pass
        return None  # 専用メモリの空きは標準の OpenCL では取得できない

    def create(self, stack, kind, *args):
        error = I()
        obj = getattr(self.d, "clCreate" + kind)(*args, c.byref(error))
        check(error.value)
        if not obj: raise RuntimeError("OpenCL: null " + kind)
        stack.callback(getattr(self.d, "clRelease" + dict(Buffer="MemObject", ProgramWithSource="Program").get(kind, kind)), obj)
        return P(obj)

    def prepare(self):
        if self.kernel: return
        with ExitStack() as stack:
            ctx = self.create(stack, "Context", None, 1, c.byref(self.id), None, None)
            queue = self.create(stack, "CommandQueue", ctx, self.id, 0)
            prog = self.create(stack, "ProgramWithSource", ctx, 1, c.byref(c.c_char_p(SOURCE)), None)
            check(self.d.clBuildProgram(prog, 1, c.byref(self.id), b"", None, None))
            self.areas = self.create(stack, "Kernel", prog, b"areas")
            self.kernel = self.create(stack, "Kernel", prog, b"relax")
            self.ctx, self.queue, self.stack = ctx, queue, stack.pop_all()

    def close(self):
        self.stack.close()
        self.kernel = None

    def normals(self, V, T, ptr, faces):
        d, queue = self.d, self.queue
        out = np.empty((len(ptr)-1, 3), np.float64)
        with ExitStack() as stack:
            for i, v in enumerate((V, T, ptr, faces, out)):
                a = np.ascontiguousarray(v, np.float64 if i in (0, 4) else np.int32)
                buf = self.create(stack, "Buffer", self.ctx, 2 if i == 4 else 36,
                                  a.nbytes, None if i == 4 else a.ctypes.data)
                check(d.clSetKernelArg(self.areas, i, c.sizeof(P), c.byref(buf)))
            n = S(len(out))
            check(d.clEnqueueNDRangeKernel(queue, self.areas, 1, None, c.byref(n), None, 0, None, None))
            check(d.clEnqueueReadBuffer(queue, buf, 1, 0, out.nbytes, out.ctypes.data, 0, None, None))
        return out

    def run(self, M, X, rows, deg, steps, rounds, blend):
        self.prepare()
        d, kernel, queue = self.d, self.kernel, self.queue
        def arg(i, value):
            check(d.clSetKernelArg(kernel, i, c.sizeof(value), c.byref(value)))
        with ExitStack() as stack:
            def copy(a, dtype, flags=4):
                a = np.ascontiguousarray(a, dtype)
                return self.create(stack, "Buffer", self.ctx, 32 | flags, a.nbytes, a.ctypes.data)
            for i, a in enumerate((M.indptr, M.indices, M.data, rows, deg)):
                arg(i, copy(a, np.float64 if i in (2, 4) else np.int32))
            scale = [copy(s, np.float64) for s in steps]
            x, y = copy(X, np.float64, 1), copy(X, np.float64, 1)
            arg(8, I(blend))
            n = S(len(rows))
            out = np.empty(X.shape, np.float64)
            try:
                for t in range(rounds):
                    arg(5, scale[t % 2])
                    arg(6, x)
                    arg(7, y)
                    check(d.clEnqueueNDRangeKernel(queue, kernel, 1, None, c.byref(n), None, 0, None, None))
                    x, y = y, x
                check(d.clEnqueueReadBuffer(queue, x, 1, 0, out.nbytes, out.ctypes.data, 0, None, None))
            except Exception:
                d.clFinish(queue)
                raise
            return out
