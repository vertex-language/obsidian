#[allow(unused_imports)]
use super::*;

#[test]
fn test_jit_inline_asm_global_asm_and_emulated_tls() {
    use obsidian::ir::{
        AsmOperand, AsmOptions, AsmRegSpec, CallConv, Function, InlineAsmData, Linkage, Module,
        Target, TlsModel, Type,
    };
    use obsidian::jit::JitModule;

    // 1. Live Apple Silicon execution of `global_asm`, `Opcode::InlineAsm` (In/Out/InOut/Const/
    //    explicit phys reg/local numeric label loop/clobber_abi), and `no_prologue` inline asm!
    let mut m = Module::new("jit_asm_test", Target::aarch64_macos());
    let sym_global_add3 = m.add_extern_fn(
        "global_asm_add3",
        CallConv::C,
        &[Type::I64, Type::I64, Type::I64],
        &[Type::I64],
        false,
    );
    m.add_global_asm(
        ".globl global_asm_add3\n\
         global_asm_add3:\n\
             add x0, x0, x1\n\
             add x0, x0, x2\n\
             ret\n",
    );

    // Naked / `no_prologue` function implemented purely via inline assembly:
    let mut naked_fn = Function::export("naked_mul_add", &[Type::I64, Type::I64], &[Type::I64]);
    naked_fn.set_no_prologue(true);
    let _ = naked_fn.inline_asm(InlineAsmData {
        template: String::from("mul x0, x0, x1\nadd x0, x0, #5\nret"),
        operands: vec![],
        clobbers: vec![],
        clobber_abi: None,
        options: AsmOptions::NOSTACK | AsmOptions::NORETURN,
    });
    naked_fn.trap(obsidian::ir::TrapReason::Unreachable);
    m.add_function(naked_fn);

    // Function mixing normal IR, inline asm with numeric-label loop & early-clobber out & clobber_abi,
    // and calling our `global_asm_add3` routine:
    let mut f = Function::export("run_inline_asm", &[Type::I64, Type::I64], &[Type::I64]);
    let [a, count] = f.params();
    // Compute `out = a + count + 10` using a local numeric-label loop (`1: ... b.ne 1b`):
    let outs = f.inline_asm(InlineAsmData {
        template: String::from(
            "mov {0}, {1}\n\
             mov x9, {2}\n\
             cbz x9, 2f\n\
             1:\n\
             add {0}, {0}, #1\n\
             subs x9, x9, #1\n\
             b.ne 1b\n\
             2:\n\
             add {0}, {0}, #{3}",
        ),
        operands: vec![
            AsmOperand::Out {
                reg: AsmRegSpec::Reg,
                ty: Type::I64,
                late: false,
            },
            AsmOperand::In {
                reg: AsmRegSpec::Reg,
                val: a,
            },
            AsmOperand::In {
                reg: AsmRegSpec::Reg,
                val: count,
            },
            AsmOperand::Const(10),
        ],
        clobbers: vec![String::from("x9")],
        clobber_abi: Some(CallConv::C),
        options: AsmOptions::NOMEM,
    });
    // Call `global_asm_add3(outs[0], a, count)` — verifies `a` and `count` survived `clobber_abi("C")`!
    let res = f.call(sym_global_add3, &[outs[0], a, count], Type::I64);
    f.ret(&[res]);
    m.add_function(f);

    obsidian::ir::verify_module_with_options(&m, obsidian::ir::VerifyOptions::STRICT)
        .expect("strict verify inline_asm + global_asm");
    let art = obsidian::compile_module_to_artifact(&m);
    let jit = JitModule::from_artifact(&art).expect("JIT load inline_asm + global_asm");
    unsafe {
        let f_global: unsafe extern "C" fn(i64, i64, i64) -> i64 =
            jit.get_fn("global_asm_add3").unwrap();
        assert_eq!(f_global(10, 20, 30), 60);

        let f_naked: unsafe extern "C" fn(i64, i64) -> i64 = jit.get_fn("naked_mul_add").unwrap();
        assert_eq!(f_naked(6, 7), 47);

        let f_inline: unsafe extern "C" fn(i64, i64) -> i64 = jit.get_fn("run_inline_asm").unwrap();
        // a = 100, count = 7 -> outs[0] = 100 + 7 + 10 = 117 -> global_asm_add3(117, 100, 7) = 224
        assert_eq!(f_inline(100, 7), 224);
        // a = 50, count = 0 -> outs[0] = 60 -> global_asm_add3(60, 50, 0) = 110
        assert_eq!(f_inline(50, 0), 110);
    }

    // 2. Live Apple Silicon JIT execution of Emulated TLS (`TlsModel::Emulated`):
    #[repr(C)]
    struct EmutlsControl {
        size: usize,
        align: usize,
        offset: usize,
        templ: *const u8,
    }
    static mut EMUTLS_STORAGE: [u8; 64] = [0u8; 64];
    static mut EMUTLS_NEXT_OFF: usize = 0;

    unsafe extern "C" fn host_emutls_get_address(ctrl: *mut EmutlsControl) -> *mut u8 {
        unsafe {
            let c = &mut *ctrl;
            if c.offset == 0 {
                let off = EMUTLS_NEXT_OFF;
                EMUTLS_NEXT_OFF += c.size.max(8);
                c.offset = off + 1; // 1-based slot marker
                let dst = core::ptr::addr_of_mut!(EMUTLS_STORAGE).cast::<u8>().add(off);
                if !c.templ.is_null() {
                    core::ptr::copy_nonoverlapping(c.templ, dst, c.size);
                } else {
                    core::ptr::write_bytes(dst, 0, c.size);
                }
            }
            core::ptr::addr_of_mut!(EMUTLS_STORAGE)
                .cast::<u8>()
                .add(c.offset - 1)
        }
    }

    let mut m_tls = Module::new(
        "jit_emutls",
        Target::aarch64_macos().with_tls_model(TlsModel::Emulated),
    );
    let tl_init = m_tls.add_tls_bytes_with_linkage(
        "EMU_COUNTER",
        &1000i64.to_le_bytes(),
        8,
        &[],
        Linkage::Export,
    );
    let tl_zero = m_tls.add_tls_bytes_with_linkage(
        "EMU_ZERO",
        &0i64.to_le_bytes(),
        8,
        &[],
        Linkage::Local,
    );
    let mut bump = Function::export("bump_emutls", &[Type::I64], &[Type::I64]);
    let [delta] = bump.params();
    let p_init = bump.ptr_sym(tl_init, 0);
    let p_zero = bump.ptr_sym(tl_zero, 0);
    let old_init = bump.i64_load(p_init, 0);
    let new_init = bump.i64_add(old_init, delta);
    bump.i64_store(p_init, new_init, 0);
    let old_zero = bump.i64_load(p_zero, 0);
    let new_zero = bump.i64_add_imm(old_zero, 1);
    bump.i64_store(p_zero, new_zero, 0);
    let combined = bump.i64_add(new_init, new_zero);
    bump.ret(&[combined]);
    m_tls.add_function(bump);

    let art_tls = obsidian::compile_module_to_artifact(&m_tls);
    let jit_tls = JitModule::from_artifact_with_resolver(&art_tls, |name| {
        if name == "__emutls_get_address" {
            Some(host_emutls_get_address as *const u8)
        } else {
            None
        }
    })
    .expect("JIT load Emulated TLS module");
    unsafe {
        let f_bump: unsafe extern "C" fn(i64) -> i64 = jit_tls.get_fn("bump_emutls").unwrap();
        // First call: EMU_COUNTER initialized from `__emutls_t.EMU_COUNTER` (1000) + 5 = 1005, EMU_ZERO = 0 + 1 = 1 -> 1006
        assert_eq!(f_bump(5), 1006);
        // Second call: EMU_COUNTER = 1005 + 10 = 1015, EMU_ZERO = 1 + 1 = 2 -> 1017
        assert_eq!(f_bump(10), 1017);
    }
}
