#!/usr/bin/env python3
"""Runs one kernel of a PTX module on an NVIDIA GPU and prints its buffers.

    run_cuda.py PTX KERNEL THREADS GROUP ARG...
    run_cuda.py --info

ARG is one of:
    buf:f32:1,2,3   a device buffer holding these values (also i8, u8, i16, u16, i32, u32,
                    i64, u64, f16, f64)
    zero:f32:N      a device buffer of N zeros (the same types)
    val:i32:5       a scalar kernel parameter (also val:f32, val:i64, val:f16, val:f64)
    group:N         N bytes of dynamic shared memory (a ptr(group) parameter; no slot of its own)

THREADS is the grid size in threads, a multiple of GROUP (the block size). Both are N, NxM
or NxMxK for one, two or three dimensions; GROUP divides THREADS in each. Prints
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


def to_f32(x):
    """`x` rounded to the nearest f32, as a Python float.

    `struct.pack("<f", x)` raises OverflowError for doubles just above FLT_MAX, such as
    3.4028235e38, which is how Rust prints f32::MAX; a C conversion rounds them to FLT_MAX.
    """
    return ctypes.c_float(x).value


def pack_f32(x):
    return bytes(ctypes.c_float(x))


def short_f32(v):
    """The shortest decimal that reads back as the same f32, like Swift's Float description."""
    if v != v:
        return "nan"
    if v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"
    for p in range(1, 10):
        s = "%.*g" % (p, v)
        if to_f32(float(s)) == v:
            break
    # Python's repr of those digits: 1520.0 rather than %g's 1.52e+03.
    return repr(float(s))


def fmt_value(ty, v):
    if ty == "f32":
        return short_f32(v)
    if ty in ("f16", "f64"):
        if v != v:
            return "nan"
        s = repr(v)
        return s if v not in (float("inf"), float("-inf")) else ("inf" if v > 0 else "-inf")
    return str(v)


FORMATS = {
    "f32": ("<f", 4),
    "f64": ("<d", 8),
    "f16": ("<e", 2),
    "i8": ("<b", 1),
    "u8": ("<B", 1),
    "i16": ("<h", 2),
    "u16": ("<H", 2),
    "i32": ("<i", 4),
    "u32": ("<I", 4),
    "i64": ("<q", 8),
    "u64": ("<Q", 8),
}


def dims(text):
    """`N`, `NxM` or `NxMxK` as three sizes."""
    parts = [int(p) for p in text.split("x")]
    if not 1 <= len(parts) <= 3:
        fail(f"bad size {text}")
    return parts + [1] * (3 - len(parts))


def main():
    args = sys.argv[1:]
    if args == ["--info"]:
        print(f"sm_{compute_capability(init())}")
        return
    if len(args) < 4:
        fail(__doc__)
    ptx_path, kernel, threads, group = args[0], args[1], dims(args[2]), dims(args[3])
    if any(t % g != 0 for t, g in zip(threads, group)):
        fail("THREADS must be a multiple of GROUP in each dimension")
    grid = [t // g for t, g in zip(threads, group)]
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
                if ty == "f32":
                    data = b"".join(pack_f32(float(x)) for x in items)
                elif ty in ("f16", "f64"):
                    data = b"".join(struct.pack(fmt, float(x)) for x in items)
                else:
                    data = b"".join(struct.pack(fmt, int(x)) for x in items)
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
            elif ty == "f64":
                params.append(ctypes.c_double(float(text)))
            elif ty == "f16":
                params.append(ctypes.c_uint16(struct.unpack("<H", struct.pack("<e", float(text)))[0]))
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
    code = cu.cuLaunchKernel(func, *grid, *group, shared, None, arg_ptrs, None)
    check(code, "cuLaunchKernel")
    check(cu.cuCtxSynchronize(), "kernel")

    for i, ty, ptr, count in buffers:
        fmt, size = FORMATS[ty]
        host = ctypes.create_string_buffer(max(count * size, 1))
        if count:
            check(cu.cuMemcpyDtoH_v2(host, ptr, count * size), "cuMemcpyDtoH")
        vals = struct.unpack("<" + fmt[1] * count, host.raw[: count * size])
        text = ",".join(fmt_value(ty, v) for v in vals)
        print(f"arg{i}: {text}")


main()
