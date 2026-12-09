#!/usr/bin/env python3
"""Runs one kernel of a PTX module on an NVIDIA GPU and prints its buffers.

    run_cuda.py PTX KERNEL THREADS GROUP ARG...
    run_cuda.py --info

ARG is one of:
    buf:f32:1,2,3   a device buffer holding these values (also buf:i32, buf:u32, buf:i64)
    zero:f32:N      a device buffer of N zeros (also zero:i32, zero:u32, zero:i64)
    val:i32:5       a scalar kernel parameter (also val:f32, val:i64)
    group:N         N bytes of dynamic shared memory (a ptr(group) parameter; no slot of its own)

THREADS is the grid size in threads, a multiple of GROUP (the block size). Prints
`argI: v,v,...` for each buffer after the launch, I counting buf, zero and val arguments.
Exits non-zero with a message (the JIT log included) if loading, launching or the kernel fails.

`--info` prints the first device's compute capability as `sm_NN`, or exits non-zero with
"no CUDA device" when there is no driver or no device.

Only Python's standard library is used: the CUDA driver API through ctypes.
"""

import ctypes
import struct
import sys


def fail(msg):
    sys.stderr.write(msg + "\n")
    sys.exit(1)


def load_driver():
    names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    for n in names:
        try:
            return ctypes.CDLL(n)
        except OSError:
            pass
    return None


cu = load_driver()
if cu is None:
    fail("no CUDA device: the CUDA driver library is not installed")


def err_text(code):
    s = ctypes.c_char_p()
    cu.cuGetErrorName(code, ctypes.byref(s))
    name = s.value.decode() if s.value else str(code)
    cu.cuGetErrorString(code, ctypes.byref(s))
    return name + (": " + s.value.decode() if s.value else "")


def check(code, what, log=None):
    if code != 0:
        msg = f"{what}: {err_text(code)}"
        if log:
            msg += "\n" + log
        fail(msg)


def init():
    if cu.cuInit(0) != 0:
        fail("no CUDA device: cuInit failed")
    n = ctypes.c_int()
    check(cu.cuDeviceGetCount(ctypes.byref(n)), "cuDeviceGetCount")
    if n.value == 0:
        fail("no CUDA device")
    dev = ctypes.c_int()
    check(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    return dev


def compute_capability(dev):
    major, minor = ctypes.c_int(), ctypes.c_int()
    check(cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev), "cuDeviceGetAttribute")
    check(cu.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev), "cuDeviceGetAttribute")
    return major.value * 10 + minor.value


def short_f32(v):
    """The shortest decimal that reads back as the same f32, like Swift's Float description."""
    if v != v:
        return "nan"
    if v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"
    for p in range(1, 10):
        s = "%.*g" % (p, v)
        if struct.unpack("<f", struct.pack("<f", float(s)))[0] == v:
            break
    if "e" not in s and "." not in s:
        s += ".0"
    return s


FORMATS = {"f32": ("<f", 4), "i32": ("<i", 4), "u32": ("<I", 4), "i64": ("<q", 8)}


def main():
    args = sys.argv[1:]
    if args == ["--info"]:
        print(f"sm_{compute_capability(init())}")
        return
    if len(args) < 4:
        fail(__doc__)
    ptx_path, kernel, threads, group = args[0], args[1], int(args[2]), int(args[3])
    if threads % group != 0:
        fail("THREADS must be a multiple of GROUP")
    dev = init()
    ctx = ctypes.c_void_p()
    check(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    with open(ptx_path, "rb") as f:
        image = f.read() + b"\0"
    # Ask the JIT for its error and info logs.
    log_size = 1 << 16
    err_log = ctypes.create_string_buffer(log_size)
    info_log = ctypes.create_string_buffer(log_size)
    opts = (ctypes.c_int * 4)(5, 6, 3, 4)  # ERROR_LOG_BUFFER, its size, INFO_LOG_BUFFER, its size
    vals = (ctypes.c_void_p * 4)(
        ctypes.cast(err_log, ctypes.c_void_p).value, log_size, ctypes.cast(info_log, ctypes.c_void_p).value, log_size
    )
    module = ctypes.c_void_p()
    code = cu.cuModuleLoadDataEx(ctypes.byref(module), image, 4, opts, vals)
    check(code, "cuModuleLoadDataEx", err_log.value.decode(errors="replace"))
    func = ctypes.c_void_p()
    check(cu.cuModuleGetFunction(ctypes.byref(func), module, kernel.encode()), f"cuModuleGetFunction {kernel}")

    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    params = []  # ctypes values, kept alive until the launch
    buffers = []  # (index, ty, device pointer, count)
    shared = 0
    index = 0
    for spec in args[4:]:
        parts = spec.split(":", 2)
        kind = parts[0]
        if kind in ("buf", "zero"):
            ty = parts[1]
            if ty not in FORMATS:
                fail(f"bad type in {spec}")
            fmt, size = FORMATS[ty]
            if kind == "zero":
                count = int(parts[2])
                data = bytes(count * size)
            else:
                items = parts[2].split(",")
                count = len(items)
                conv = float if ty == "f32" else int
                data = b"".join(struct.pack(fmt, conv(x)) for x in items)
            ptr = ctypes.c_uint64()
            check(cu.cuMemAlloc_v2(ctypes.byref(ptr), max(len(data), 8)), "cuMemAlloc")
            if data:
                check(cu.cuMemcpyHtoD_v2(ptr.value, data, len(data)), "cuMemcpyHtoD")
            params.append(ctypes.c_uint64(ptr.value))
            buffers.append((index, ty, ptr.value, count))
            index += 1
        elif kind == "val":
            ty, text = parts[1], parts[2]
            if ty == "f32":
                params.append(ctypes.c_float(float(text)))
            elif ty == "i64":
                params.append(ctypes.c_int64(int(text)))
            else:
                params.append(ctypes.c_int32(int(text)))
            index += 1
        elif kind == "group":
            shared = int(parts[1])
        else:
            fail(f"bad argument {spec}")

    arg_ptrs = (ctypes.c_void_p * max(len(params), 1))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
    if shared > 48 * 1024:
        check(cu.cuFuncSetAttribute(func, 8, shared), "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)")
    code = cu.cuLaunchKernel(func, threads // group, 1, 1, group, 1, 1, shared, None, arg_ptrs, None)
    check(code, "cuLaunchKernel")
    check(cu.cuCtxSynchronize(), "kernel")

    for i, ty, ptr, count in buffers:
        fmt, size = FORMATS[ty]
        host = ctypes.create_string_buffer(max(count * size, 1))
        if count:
            check(cu.cuMemcpyDtoH_v2(host, ptr, count * size), "cuMemcpyDtoH")
        vals = struct.unpack("<" + fmt[1] * count, host.raw[: count * size])
        text = ",".join(short_f32(v) if ty == "f32" else str(v) for v in vals)
        print(f"arg{i}: {text}")


main()
