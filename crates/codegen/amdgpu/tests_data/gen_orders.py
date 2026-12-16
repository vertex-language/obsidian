#!/usr/bin/env python3
"""Writes orders.obs, and orders.s, orders_gfx12.s and orders_gfx942.s: what `llc` makes of the same kernels.

    python3 gen_orders.py /opt/homebrew/opt/llvm/bin
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Each op after a pending device load, device store and LDS store, then a device load.
L=[('relaxed','monotonic'),('acquire','acquire'),('release','release'),('acqrel','acq_rel'),('seqcst','seq_cst')]
T={'d':('ptr addrspace(1)','%m','agent'),'g':('ptr addrspace(3)','%l','workgroup'),'f':('ptr','%f','agent')}
ll = ['target triple = "amdgcn-amd-amdhsa"','@lds = internal addrspace(3) global [8 x i32] poison, align 4']
ob = []
def add(name,body,obody):
    generic = '%f' in body
    sel = '''%cc = icmp eq i32 %c, 77
 %m0 = addrspacecast ptr addrspace(1) %m to ptr
 %l0 = addrspacecast ptr addrspace(3) getelementptr (i8, ptr addrspace(3) @lds, i32 4) to ptr
 %f = select i1 %cc, ptr %m0, ptr %l0
 ''' if generic else ''
    osel = '''%k = i32.const 77
    %cc = i32.cmp.eq %c, %k
    %g2 = ptr.sym @lds
    %l2 = ptr.add %g2, %four
    %f = ptr.select %cc, %m, %l2
    ''' if generic else ''
    ll.append(f'''define amdgpu_kernel void @{name}(ptr addrspace(1) noalias %a, ptr addrspace(1) noalias %b, ptr addrspace(1) %m, i32 %v, i32 %c) {{
 %i = call i32 @llvm.amdgcn.workitem.id.x()
 {sel}%l = getelementptr i8, ptr addrspace(3) @lds, i32 4
 %z = zext i32 %i to i64
 %pa = getelementptr i32, ptr addrspace(1) %a, i64 %z
 %x = load i32, ptr addrspace(1) %pa
 %b20 = getelementptr i8, ptr addrspace(1) %b, i64 20
 %b40 = getelementptr i8, ptr addrspace(1) %b, i64 40
 store i32 %v, ptr addrspace(1) %b
 store i32 %v, ptr addrspace(3) @lds
 {body}
 store i32 %x, ptr addrspace(1) %b40
 ret void
}}''')
    ob.append(f'''export kernel fn @{name}(%a: ptr(device, i32), %b: ptr(device, i32), %m: ptr(device, i32), %v: i32, %c: i32) {{
entry:
    %i = gpu.thread_id.x
    %four = i64.const 4
    {osel}%g = ptr.sym @lds
    %l = ptr.add %g, %four
    %z = i64.ext.u %i
    %zz = i64.mul %z, %four
    %pa = ptr.add %a, %zz
    %x = i32.load %pa
    i32.store %b, %v
    i32.store %g, %v
    {obody}
    i32.store %b, %x, offset=40
    ret
}}''')
for sp,(P,p,sc) in T.items():
    s=f'syncscope("{sc}") '
    for n,l in L:
        add(f'rmw_{sp}_{n}',f'%r = atomicrmw add {P} {p}, i32 %v {s}{l}\n store i32 %r, ptr addrspace(1) %b20',f'%r = i32.atomic.rmw.add.{n} {p}, %v\n    i32.store %b, %r, offset=20')
        add(f'rmwn_{sp}_{n}',f'%r = atomicrmw add {P} {p}, i32 %v {s}{l}',f'%r = i32.atomic.rmw.add.{n} {p}, %v')
        add(f'cas_{sp}_{n}',f'%r = cmpxchg {P} {p}, i32 %c, i32 %v {s}{l} {"monotonic" if n in("relaxed","release") else "acquire" if n!="seqcst" else "seq_cst"}\n %y = extractvalue {{i32,i1}} %r, 0\n store i32 %y, ptr addrspace(1) %b20',f'%r, %ok = i32.atomic.cas.{n} {p}, %c, %v\n    i32.store %b, %r, offset=20')
        if n in('relaxed','acquire','seqcst'): add(f'load_{sp}_{n}',f'%r = load atomic i32, {P} {p} {s}{l}, align 4\n store i32 %r, ptr addrspace(1) %b20',f'%r = i32.atomic.load.{n} {p}\n    i32.store %b, %r, offset=20')
        if n in('relaxed','release','seqcst'): add(f'store_{sp}_{n}',f'store atomic i32 %v, {P} {p} {s}{l}, align 4',f'i32.atomic.store.{n} {p}, %v')
for n,l in L[1:]: add(f'fence_{n}',f'fence syncscope("agent") {l}',f'mem.fence.{n}')
add('barrier_dg','fence syncscope("workgroup") release\n call void @llvm.amdgcn.s.barrier()\n fence syncscope("workgroup") acquire','gpu.barrier device, group')
ll.append('declare i32 @llvm.amdgcn.workitem.id.x()\ndeclare void @llvm.amdgcn.s.barrier()')
with open(os.path.join(HERE, 'orders.obs'), 'w') as f:
    f.write('\nglobal @lds: [32 x i8], align=4, space(group)\n\n' + '\n\n'.join(ob) + '\n')
for cpu, out in [('gfx1100', 'orders.s'), ('gfx1201', 'orders_gfx12.s'), ('gfx942', 'orders_gfx942.s')]:
    # (Without the pass that turns an atomic of the whole wave into one of its first lane.)
    llc = [os.path.join(sys.argv[1], 'llc'), '-mcpu=' + cpu, '-amdgpu-atomic-optimizer-strategy=None', '-o', '-']
    asm = subprocess.run(llc, input='\n'.join(ll), capture_output=True, text=True, check=True).stdout
    # The instructions alone.
    keep = [l.split(';')[0].rstrip() for l in asm.splitlines()]
    keep = keep[:next(i for i, l in enumerate(keep) if '.AMDGPU.csdata' in l and '.section' in l and not any(x.startswith('\t') and x[1] != '.' for x in keep[i:]))]
    keep = [l for l in keep if l and (l.endswith(':') and l[0] not in '.\t ' or l.startswith('\t') and l[1] not in '.\t')]
    with open(os.path.join(HERE, out), 'w') as f:
        f.write('\n'.join(keep) + '\n')
