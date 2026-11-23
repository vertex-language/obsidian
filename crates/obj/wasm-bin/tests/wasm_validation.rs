//! Live validation & execution tests for `obsidian-wasm-bin` using `wasm-validate`,
//! `wasm-objdump`, and Node.js V8 WebAssembly when available on the host.

use std::process::Command;

use obsidian_ir::{Linkage, Target};
use obsidian_obj::{Artifact, Reloc, RelocKind, SectionId};
use obsidian_wasm_bin::defs::OP_END;
use obsidian_wasm_bin::leb::{push_sleb128_i32_fixed5, push_uleb128_u32_fixed5};
use obsidian_wasm_bin::*;

fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[test]
fn test_wasm_binary_validates_and_runs_live_in_v8() {
    let mut m = WasmModule::new();
    let ty_log = m.add_type(FuncType::new(&[ValType::I32], &[]));
    let ty_add = m.add_type(FuncType::new(&[ValType::I32, ValType::I32], &[ValType::I32]));

    let imp_log = m.add_import_function("env", "log_i32", ty_log);
    let mem_idx = m.add_memory(Limits::new(1, Some(2)));
    let glob_idx = m.add_global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
        },
        ConstExpr::I32Const(100),
    );

    // fn add_and_bump(a: i32, b: i32) -> i32 {
    //   let sum = a + b + global[0];
    //   global[0] = sum;
    //   log_i32(sum);
    //   sum
    // }
    let body = FuncBody::new(
        &[(1, ValType::I32)],
        &[
            0x20, 0x00, // local.get 0
            0x20, 0x01, // local.get 1
            0x6A,       // i32.add
            0x23, 0x00, // global.get 0
            0x6A,       // i32.add
            0x22, 0x02, // local.tee 2
            0x24, 0x00, // global.set 0
            0x20, 0x02, // local.get 2
            0x10, imp_log as u8, // call log_i32
            0x20, 0x02, // local.get 2
        ],
    );
    let fn_idx = m.add_function(ty_add, body);
    m.add_export("memory", ExportKind::Memory, mem_idx);
    m.add_export("counter", ExportKind::Global, glob_idx);
    m.add_export("add_and_bump", ExportKind::Function, fn_idx);
    m.add_data_segment(DataSegment::active_mem0(0, b"hello wasm!\0".to_vec()));

    let bytes = m.encode();
    let tmp = std::env::temp_dir().join("obsidian_wasm_live_test.wasm");
    std::fs::write(&tmp, &bytes).expect("write .wasm");

    if tool_available("wasm-validate") {
        let out = Command::new("wasm-validate")
            .arg(&tmp)
            .output()
            .expect("run wasm-validate");
        assert!(
            out.status.success(),
            "wasm-validate failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    if tool_available("node") {
        let js = format!(
            r#"
const fs = require('fs');
const bytes = fs.readFileSync({:?});
const logged = [];
WebAssembly.instantiate(bytes, {{
  env: {{ log_i32: (v) => logged.push(v) }}
}}).then(({{ instance }}) => {{
  const r1 = instance.exports.add_and_bump(15, 27);
  const r2 = instance.exports.add_and_bump(5, 3);
  const mem = new Uint8Array(instance.exports.memory.buffer, 0, 11);
  const str = Buffer.from(mem).toString('utf8');
  const g = instance.exports.counter.value;
  if (r1 !== 142 || r2 !== 150 || g !== 150 || str !== 'hello wasm!' || logged.join(',') !== '142,150') {{
    console.error('MISMATCH:', {{ r1, r2, g, str, logged }});
    process.exit(1);
  }}
  console.log('OK:' + r1 + ':' + r2 + ':' + str);
}});
"#,
            tmp.to_str().unwrap()
        );
        let out = Command::new("node")
            .args(["-e", &js])
            .output()
            .expect("run node WebAssembly");
        assert!(
            out.status.success(),
            "node WebAssembly execution failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK:142:150:hello wasm!");
    }

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_wasm_relocatable_object_parsed_by_wasm_objdump() {
    let mut art = Artifact::new("reloc_wasm_test", Target::wasm32_wasi());
    let imp_sym = art.declare_import("ext_helper");
    let ro_sym = art.define_rodata("GREETING", Linkage::Local, 4, b"hello\0");
    let data_sym = art.define_data("PTR_SLOT", Linkage::Export, 4, &[1, 0, 0, 0]);
    let _bss_sym = art.define_bss("ZERO_BUF", Linkage::Local, 4, 8);

    // Raw Wasm body: 0 locals; i32.const @GREETING (5B sleb); drop; call @ext_helper (5B uleb); end
    let mut body = vec![0x00, 0x41];
    let data_rel_off = body.len() as u32;
    push_sleb128_i32_fixed5(&mut body, 0);
    body.push(0x1A); // drop
    body.push(0x10); // call
    let call_rel_off = body.len() as u32;
    push_uleb128_u32_fixed5(&mut body, 0);
    body.push(OP_END);

    let _fn_sym = art.define_function("run_me", Linkage::Export, 1, 0x00, &body);
    art.add_reloc(Reloc {
        section: SectionId::Text,
        offset: data_rel_off,
        sym: ro_sym,
        kind: RelocKind::Abs32,
        addend: 0,
    });
    art.add_reloc(Reloc {
        section: SectionId::Text,
        offset: call_rel_off,
        sym: imp_sym,
        kind: RelocKind::PcRel32,
        addend: 0,
    });
    art.add_reloc(Reloc {
        section: SectionId::Data,
        offset: 0,
        sym: ro_sym,
        kind: RelocKind::Abs32,
        addend: 0,
    });
    let _ = data_sym;

    let wasm = emit_relocatable_wasm(&art);
    let tmp = std::env::temp_dir().join("obsidian_wasm_reloc_test.o");
    std::fs::write(&tmp, &wasm).expect("write relocatable .wasm");

    if tool_available("wasm-validate") {
        let out = Command::new("wasm-validate")
            .arg(&tmp)
            .output()
            .expect("run wasm-validate");
        assert!(
            out.status.success(),
            "wasm-validate failed on relocatable wasm: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    if tool_available("wasm-objdump") {
        let out = Command::new("wasm-objdump")
            .args(["-x", tmp.to_str().unwrap()])
            .output()
            .expect("run wasm-objdump -x");
        assert!(
            out.status.success(),
            "wasm-objdump -x failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let txt = String::from_utf8_lossy(&out.stdout);
        assert!(txt.contains("linking"), "missing linking section:\n{txt}");
        assert!(txt.contains("reloc.CODE"), "missing reloc.CODE section:\n{txt}");
        assert!(txt.contains("reloc.DATA"), "missing reloc.DATA section:\n{txt}");
        assert!(txt.contains("R_WASM_MEMORY_ADDR_SLEB"), "missing R_WASM_MEMORY_ADDR_SLEB:\n{txt}");
        assert!(txt.contains("R_WASM_FUNCTION_INDEX_LEB"), "missing R_WASM_FUNCTION_INDEX_LEB:\n{txt}");
        assert!(txt.contains("R_WASM_MEMORY_ADDR_I32"), "missing R_WASM_MEMORY_ADDR_I32:\n{txt}");
        assert!(txt.contains("run_me"), "missing symbol run_me:\n{txt}");
        assert!(txt.contains("ext_helper"), "missing symbol ext_helper:\n{txt}");
        assert!(txt.contains("GREETING"), "missing symbol GREETING:\n{txt}");
        assert!(txt.contains("PTR_SLOT"), "missing symbol PTR_SLOT:\n{txt}");
    }

    let _ = std::fs::remove_file(&tmp);
}
