#!/usr/bin/env python3
"""Runs a batch of kernels on an AMD GPU and compares what they write with what is expected.

    run_hip.py jobs.bin [--verbose] [--save results.bin]

`jobs.bin` is what the tests write with OBSIDIAN_AMDGPU_JOBS=<file>: for each kernel its code
object, its arguments, and the buffers as the simulator left them. `--save` writes the buffers
as the GPU left them; with OBSIDIAN_AMDGPU_RESULTS=<that file> the tests then judge those
themselves, which allows for what may differ (the sign of a NaN, the last digits of an
approximate function). Needs only libamdhip64.

A job, all integers little endian (`bytes` is a u32 length, then that many):
    b"JOB1", bytes label, bytes kernel, bytes code object, u32 groups[3], u32 size[3],
    u32 count, then per argument: u8 kind, bytes data
        kind 0: a buffer, followed by `bytes` expected afterwards
        kind 1: a value
        kind 2: a ptr(group), data = u32 size

A result: the label's first 16 bytes, u32 count, then `bytes` per buffer.
"""
import ctypes as C
import struct
import sys


def load_hip():
    for name in ("libamdhip64.so", "/opt/rocm/lib/libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            return C.CDLL(name)
        except OSError:
            pass
    sys.exit("libamdhip64.so was not found")


hip = load_hip()
hip.hipGetErrorString.restype = C.c_char_p


class HipError(Exception):
    pass


def check(code, what):
    if code != 0:
        raise HipError(f"{what}: {hip.hipGetErrorString(code).decode()} ({code})")


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, n):
        self.at += n
        return self.data[self.at - n : self.at]

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def bytes(self):
        return self.take(self.u32())


def jobs(data):
    r = Reader(data)
    while r.at < len(data):
        assert r.take(4) == b"JOB1", f"not a job at byte {r.at - 4}"
        label, kernel, code = r.bytes().decode(), r.bytes().decode(), r.bytes()
        groups, size = [r.u32() for _ in range(3)], [r.u32() for _ in range(3)]
        args = []
        for _ in range(r.u32()):
            kind = r.take(1)[0]
            body = r.bytes()
            args.append((kind, body, r.bytes() if kind == 0 else None))
        yield label, kernel, code, groups, size, args


def run(kernel, code, groups, size, args):
    """The buffers afterwards."""
    module, func = C.c_void_p(), C.c_void_p()
    check(hip.hipModuleLoadData(C.byref(module), code), "hipModuleLoadData")
    buffers, shared = [], 0
    try:
        check(hip.hipModuleGetFunction(C.byref(func), module, kernel.encode()), "hipModuleGetFunction")
        holders = []
        for kind, body, _ in args:
            if kind == 0:
                p = C.c_void_p()
                check(hip.hipMalloc(C.byref(p), C.c_size_t(max(len(body), 1))), "hipMalloc")
                buffers.append((p, len(body)))
                if body:
                    check(hip.hipMemcpyHtoD(p, C.c_char_p(body), C.c_size_t(len(body))), "hipMemcpyHtoD")
                holders.append(p)
            elif kind == 1:
                holders.append(C.create_string_buffer(body, len(body)))
            else:
                # Group memory is the launch's dynamic size, not a kernel argument: HIP takes
                # the arguments the metadata lists, and a placeholder here would shift the rest.
                shared = struct.unpack("<I", body)[0]
        params = (C.c_void_p * max(len(holders), 1))(*[C.cast(C.byref(h), C.c_void_p) for h in holders])
        check(hip.hipModuleLaunchKernel(func, *groups, *size, shared, None, params, None), "hipModuleLaunchKernel")
        check(hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
        out = []
        for p, n in buffers:
            host = C.create_string_buffer(max(n, 1))
            if n:
                check(hip.hipMemcpyDtoH(host, p, C.c_size_t(n)), "hipMemcpyDtoH")
            out.append(host.raw[:n])
        return out
    finally:
        for p, _ in buffers:
            hip.hipFree(p)
        hip.hipModuleUnload(module)


def main():
    verbose = "--verbose" in sys.argv
    check(hip.hipInit(0), "hipInit")
    name = C.create_string_buffer(256)
    hip.hipDeviceGetName(name, 256, 0)
    print(f"on {name.value.decode()}", flush=True)
    save = open(sys.argv[sys.argv.index("--save") + 1], "wb") if "--save" in sys.argv else None
    good = bad = 0
    for label, kernel, code, groups, size, args in jobs(open(sys.argv[1], "rb").read()):
        try:
            out = run(kernel, code, groups, size, args)
        except HipError as e:
            print(f"FAIL {label}: {e}", flush=True)
            bad += 1
            continue
        if save:
            save.write(label.encode()[:16] + struct.pack("<I", len(out)))
            for b in out:
                save.write(struct.pack("<I", len(b)) + b)
        wrong = []
        for b, (got, want) in enumerate(zip(out, [a[2] for a in args if a[0] == 0])):
            if got == want:
                continue
            for i in range(0, len(want), 4):
                if got[i : i + 4] != want[i : i + 4]:
                    wrong.append((b, i, want[i : i + 4][::-1].hex(), got[i : i + 4][::-1].hex()))
        if wrong:
            bad += 1
            print(f"FAIL {label}: {len(wrong)} dwords differ", flush=True)
            for b, i, want, got in wrong[: None if verbose else 6]:
                print(f"    buffer {b} byte {i}: want {want}, got {got}")
        else:
            good += 1
            if verbose:
                print(f"ok   {label}", flush=True)
    print(f"{good} passed, {bad} failed")
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
