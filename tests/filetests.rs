//! Filetests: `.obs` programs under `tests/filetests/`, each compiled for
//! every CPU target and run wherever this machine can run the result.
//!
//! A filetest is an ordinary `.obs` module without a `target` line, plus
//! directives in comments at the top:
//!
//! ```text
//! ; Sums 0..n with block parameters.
//! ; run: @sum_to_n(100) == 4950
//! ; run: @sum_to_n(0) == 0
//! ; targets: x86_64-linux aarch64-linux      (optional: default is every CPU target)
//! ; opt: O0 O2                               (optional: default is O0 and O2)
//! ; after O2 lacks: stack.slot, .load        (optional: after optimizing at O2, the printed
//! ; after O2 has: tailcall @f                  module has none / each of these substrings)
//! ; features: aarch64 +lse,+pmull             (optional: also run with these features on
//! ;                                             targets whose name starts with `aarch64`)
//! module @sum
//!
//! export fn @sum_to_n(%p0: i64) -> i64 { … }
//! ```
//!
//! For each file, the runner checks that the module parses, verifies, and
//! round-trips through text and bitcode. Then, for each target and each
//! optimization level, it optimizes, verifies again, compiles, emits an
//! object and reads it back. Where it can, it runs the `run:` lines too:
//!
//! - in-process with `obsidian-jit`, for the host's own target, and
//! - as a linked executable whose `main` makes each call and checks it,
//!   for the host's target and any target an installed emulator can run.
//!
//! `run:` arguments and results are integers; a function under test takes
//! and returns integer or pointer-sized values, and tests floats, vectors
//! and aggregates inside the module. Results are compared at the width of
//! the function's return type.
//!
//! All failures are collected and printed together. Set `FILETEST` to a
//! substring of a path to run only matching files.

mod common;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use common::CpuTarget;
use obsidian::{ir, opt};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Opt {
    O0,
    O1,
    O2,
    O3,
    Os,
    Oz,
}

impl Opt {
    fn parse(s: &str) -> Option<Opt> {
        Some(match s {
            "O0" => Opt::O0,
            "O1" => Opt::O1,
            "O2" => Opt::O2,
            "O3" => Opt::O3,
            "Os" => Opt::Os,
            "Oz" => Opt::Oz,
            _ => return None,
        })
    }

    fn level(self) -> opt::OptLevel {
        match self {
            Opt::O0 => opt::OptLevel::None,
            Opt::O1 => opt::OptLevel::Basic,
            Opt::O2 => opt::OptLevel::Default,
            Opt::O3 => opt::OptLevel::Aggressive,
            Opt::Os => opt::OptLevel::Size,
            Opt::Oz => opt::OptLevel::SizeMin,
        }
    }
}

/// One `; run: @f(args) == expected` line.
#[derive(Clone, Debug)]
pub struct RunLine {
    pub line: usize,
    pub func: String,
    pub args: Vec<i64>,
    pub expected: Option<i64>,
}

#[derive(Debug)]
struct FileTest {
    text: String,
    runs: Vec<RunLine>,
    targets: Vec<CpuTarget>,
    opts: Vec<Opt>,
    /// (target-name prefix, feature flags): extra variants to build.
    features: Vec<(String, String)>,
    /// What the optimized module must and must not contain, by level.
    after: Vec<AfterCheck>,
}

/// `; after O2 lacks: a, b` or `; after O2 has: a, b`.
#[derive(Clone, Debug)]
struct AfterCheck {
    line: usize,
    level: Opt,
    has: bool,
    needles: Vec<String>,
}

impl AfterCheck {
    fn check(&self, printed: &str) -> Result<(), String> {
        let bad: Vec<&str> = self
            .needles
            .iter()
            .map(String::as_str)
            .filter(|n| printed.contains(n) != self.has)
            .collect();
        if bad.is_empty() {
            return Ok(());
        }
        let what = if self.has { "is missing" } else { "still has" };
        Err(format!("line {}: the optimized module {what} {}", self.line, bad.join(", ")))
    }
}

fn parse_int(s: &str) -> Result<i64, String> {
    let s = s.trim().replace('_', "");
    let (neg, body) = match s.strip_prefix('-') {
        Some(rest) => (true, rest.to_string()),
        None => (false, s.clone()),
    };
    let magnitude = if let Some(hex) = body.strip_prefix("0x") {
        u64::from_str_radix(hex, 16).map_err(|e| format!("bad integer `{s}`: {e}"))?
    } else {
        body.parse::<u64>().map_err(|e| format!("bad integer `{s}`: {e}"))?
    };
    Ok(if neg { (magnitude as i64).wrapping_neg() } else { magnitude as i64 })
}

fn parse_run(line: usize, spec: &str) -> Result<RunLine, String> {
    let (call, expected) = match spec.split_once("==") {
        Some((c, e)) => (c.trim(), Some(parse_int(e)?)),
        None => (spec.trim(), None),
    };
    let call = call.strip_prefix('@').ok_or_else(|| format!("line {line}: `run:` needs `@function(...)`"))?;
    let open = call.find('(').ok_or_else(|| format!("line {line}: missing `(`"))?;
    let close = call.rfind(')').ok_or_else(|| format!("line {line}: missing `)`"))?;
    let func = call[..open].trim().to_string();
    let inner = call[open + 1..close].trim();
    let args = if inner.is_empty() {
        vec![]
    } else {
        inner.split(',').map(parse_int).collect::<Result<Vec<_>, _>>()?
    };
    Ok(RunLine { line, func, args, expected })
}

fn load(path: &Path) -> Result<FileTest, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut runs = vec![];
    let mut targets = common::cpu_targets();
    let mut opts = vec![Opt::O0, Opt::O2];
    let mut features = vec![];
    let mut after = vec![];
    for (i, raw) in text.lines().enumerate() {
        let Some(comment) = raw.trim().strip_prefix(';') else { continue };
        let comment = comment.trim();
        if let Some(spec) = comment.strip_prefix("run:") {
            runs.push(parse_run(i + 1, spec)?);
        } else if let Some(spec) = comment.strip_prefix("targets:") {
            targets = spec
                .split_whitespace()
                .map(|n| common::cpu_target(n).ok_or_else(|| format!("unknown target `{n}`")))
                .collect::<Result<_, _>>()?;
        } else if let Some(spec) = comment.strip_prefix("opt:") {
            opts = spec
                .split_whitespace()
                .map(|o| Opt::parse(o).ok_or_else(|| format!("unknown opt level `{o}`")))
                .collect::<Result<_, _>>()?;
        } else if let Some(spec) = comment.strip_prefix("after ") {
            let (head, list) = spec.split_once(':').ok_or_else(|| format!("line {}: `after` needs a `:`", i + 1))?;
            let mut words = head.split_whitespace();
            let level = words.next().and_then(Opt::parse).ok_or_else(|| format!("line {}: `after` needs a level", i + 1))?;
            let has = match words.next() {
                Some("has") => true,
                Some("lacks") => false,
                _ => return Err(format!("line {}: `after {level:?}` needs `has` or `lacks`", i + 1)),
            };
            let needles = list.split(',').map(|n| n.trim().to_string()).filter(|n| !n.is_empty()).collect();
            after.push(AfterCheck { line: i + 1, level, has, needles });
        } else if let Some(spec) = comment.strip_prefix("features:") {
            let (arch, flags) = spec
                .trim()
                .split_once(' ')
                .ok_or_else(|| format!("line {}: `features:` needs a target prefix and flags", i + 1))?;
            features.push((arch.to_string(), flags.trim().to_string()));
        }
    }
    for a in &after {
        if !opts.contains(&a.level) {
            opts.push(a.level);
        }
    }
    Ok(FileTest { text, runs, targets, opts, features, after })
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).expect("read filetests dir").flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect(&p, out);
        } else if p.extension().is_some_and(|e| e == "obs") {
            out.push(p);
        }
    }
}

/// Failures, grouped by file.
#[derive(Default)]
struct Report {
    /// The #[test] this report belongs to, so a JIT run can re-enter it in a child process.
    entry: &'static str,
    /// In a per-file child process: print each failure as it happens.
    stream: bool,
    failures: Vec<String>,
    checks: usize,
    jit_runs: usize,
    exec_runs: usize,
}

impl Report {
    fn check(&mut self, what: impl FnOnce() -> String, result: Result<(), String>) -> bool {
        self.checks += 1;
        match result {
            Ok(()) => true,
            Err(e) => {
                let e = e.trim().replace('\n', "\n      ");
                let msg = format!("{}: {e}", what());
                if self.stream {
                    println!("{FAILURE}{}", msg.replace('\n', "\\n"));
                }
                self.failures.push(msg);
                false
            }
        }
    }
}

fn mask(ty: ir::Type) -> u64 {
    match ty {
        ir::Type::I8 => 0xFF,
        ir::Type::I16 => 0xFFFF,
        ir::Type::I32 => 0xFFFF_FFFF,
        _ => u64::MAX,
    }
}

fn same(ty: ir::Type, a: i64, b: i64) -> bool {
    (a as u64) & mask(ty) == (b as u64) & mask(ty)
}

/// The parameter and return types of the exported function `name`.
fn signature(m: &ir::Module, name: &str) -> Option<(Vec<ir::Type>, Option<ir::Type>)> {
    let f = m.functions.iter().find(|f| f.name == name)?;
    Some((f.param_types.clone(), f.return_types.first().copied()))
}

fn is_int_like(ty: ir::Type) -> bool {
    matches!(ty, ir::Type::I8 | ir::Type::I16 | ir::Type::I32 | ir::Type::I64 | ir::Type::Ptr)
}

/// Calls `ptr` with integer arguments in the C convention and returns the
/// integer result register.
pub unsafe fn call_int(ptr: *const u8, args: &[i64]) -> Result<i64, String> {
    type A = i64;
    unsafe {
        Ok(match *args {
            [] => std::mem::transmute::<_, extern "C" fn() -> A>(ptr)(),
            [a] => std::mem::transmute::<_, extern "C" fn(A) -> A>(ptr)(a),
            [a, b] => std::mem::transmute::<_, extern "C" fn(A, A) -> A>(ptr)(a, b),
            [a, b, c] => std::mem::transmute::<_, extern "C" fn(A, A, A) -> A>(ptr)(a, b, c),
            [a, b, c, d] => std::mem::transmute::<_, extern "C" fn(A, A, A, A) -> A>(ptr)(a, b, c, d),
            [a, b, c, d, e] => std::mem::transmute::<_, extern "C" fn(A, A, A, A, A) -> A>(ptr)(a, b, c, d, e),
            [a, b, c, d, e, f] => {
                std::mem::transmute::<_, extern "C" fn(A, A, A, A, A, A) -> A>(ptr)(a, b, c, d, e, f)
            }
            [a, b, c, d, e, f, g] => {
                std::mem::transmute::<_, extern "C" fn(A, A, A, A, A, A, A) -> A>(ptr)(a, b, c, d, e, f, g)
            }
            [a, b, c, d, e, f, g, h] => {
                std::mem::transmute::<_, extern "C" fn(A, A, A, A, A, A, A, A) -> A>(ptr)(a, b, c, d, e, f, g, h)
            }
            _ => return Err(format!("{} arguments: the harness calls at most 8", args.len())),
        })
    }
}

const JIT_OK: &str = "filetest-jit: ok";
const JIT_ERR: &str = "filetest-jit: failed";

/// Set in a child process started by [`jit_in_child`]: the one case to run.
fn jit_child_label() -> Option<String> {
    std::env::var("FILETEST_JIT_CHILD").ok()
}

/// Runs one case's JIT check in a child process (this test binary again,
/// told which case by `FILETEST_JIT_CHILD`), so a crash in generated code is
/// one failed check, not the end of the whole run.
fn jit_in_child(entry: &str, rel: &str, label: &str) -> Result<(), String> {
    let out = std::process::Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
        .args([entry, "--exact", "--nocapture", "--test-threads=1", "-q"])
        .env(if entry == "filetests" { "FILETEST_ONE" } else { "FILETEST" }, rel)
        .env("FILETEST_JIT_CHILD", label)
        .output()
        .map_err(|e| format!("starting the child process: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    if stdout.lines().any(|l| l == JIT_OK) {
        return Ok(());
    }
    if let Some((_, msg)) = stdout.split_once(&format!("{JIT_ERR}\n")) {
        let msg: Vec<&str> = msg.lines().take_while(|l| !l.starts_with("test ") && !l.is_empty()).collect();
        return Err(msg.join("\n"));
    }
    Err(format!("the generated code crashed ({})", out.status))
}

/// Checks the `run:` lines in-process: loads `artifact` with `obsidian-jit`
/// and calls each function.
fn run_jit(m: &ir::Module, artifact: &obsidian::obj::Artifact, runs: &[RunLine]) -> Result<(), String> {
    let jit = common::jit_load(artifact, &[])?;
    let mut errors = vec![];
    for run in runs {
        let Some((params, ret)) = signature(m, &run.func) else {
            errors.push(format!("line {}: no function @{}", run.line, run.func));
            continue;
        };
        if params.len() != run.args.len() || !params.iter().all(|t| is_int_like(*t)) {
            errors.push(format!("line {}: @{} doesn't take {} integer arguments", run.line, run.func, run.args.len()));
            continue;
        }
        let Some(ptr) = jit.get_symbol_ptr(&run.func) else {
            errors.push(format!("line {}: the JIT image has no symbol {}", run.line, run.func));
            continue;
        };
        let args = run.args.clone();
        let ptr_bits = ptr as usize;
        let got = common::catch(move || unsafe { call_int(ptr_bits as *const u8, &args) });
        match (got, run.expected, ret) {
            (Ok(Ok(v)), Some(want), Some(ty)) if !same(ty, v, want) => errors.push(format!(
                "line {}: @{}({}) returned {} (0x{:x}), expected {}",
                run.line,
                run.func,
                join(&run.args),
                (v as u64 & mask(ty)) as i64,
                v as u64 & mask(ty),
                want
            )),
            (Ok(Err(e)), _, _) | (Err(e), _, _) => errors.push(format!("line {}: {e}", run.line)),
            _ => {}
        }
    }
    if errors.is_empty() { Ok(()) } else { Err(errors.join("\n")) }
}

fn join(args: &[i64]) -> String {
    args.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")
}

/// Adds `main() -> i32`, which makes each `run:` call and returns 0, or the
/// 1-based index of the first call that returned the wrong value.
fn add_driver(m: &mut ir::Module, runs: &[RunLine]) -> Result<(), String> {
    if m.find_symbol("main").is_some() {
        return Err("the module already has a @main, so the runner can't add its own".into());
    }
    let mut main = ir::Function::export("main", &[], &[ir::Type::I32]);
    for (i, run) in runs.iter().enumerate() {
        let (params, ret) = signature(m, &run.func).ok_or_else(|| format!("no function @{}", run.func))?;
        if params.len() != run.args.len() || !params.iter().all(|t| is_int_like(*t)) {
            return Err(format!("@{} doesn't take {} integer arguments", run.func, run.args.len()));
        }
        let callee = m.find_symbol(&run.func).ok_or_else(|| format!("no symbol @{}", run.func))?;
        let args: Vec<ir::Value> = params
            .iter()
            .zip(&run.args)
            .map(|(ty, v)| {
                if *ty == ir::Type::Ptr {
                    let k = main.i64_const(*v);
                    main.ptr_from_int(k)
                } else {
                    main.iconst(*ty, *v)
                }
            })
            .collect();
        match (ret, run.expected) {
            (Some(ty), Some(want)) if is_int_like(ty) => {
                let got = main.call(callee, &args, ty);
                let (got, want) = if ty == ir::Type::Ptr {
                    (main.ptr_to_int(ir::Type::I64, got), main.i64_const(want))
                } else {
                    (got, main.iconst(ty, want))
                };
                let cmp_ty = if ty == ir::Type::Ptr { ir::Type::I64 } else { ty };
                let wrong = main.icmp(cmp_ty, ir::IntCC::Ne, got, want);
                let fail = main.new_block(&format!("fail{i}"), &[]);
                let next = main.new_block(&format!("next{i}"), &[]);
                main.br_if(wrong, fail, &[], next, &[]);
                main.switch_to_block(fail);
                let code = main.i32_const(i as i32 + 1);
                main.ret(&[code]);
                main.switch_to_block(next);
            }
            (ret, _) => {
                main.call(callee, &args, ret.unwrap_or(ir::Type::Void));
            }
        }
    }
    let zero = main.i32_const(0);
    main.ret(&[zero]);
    m.add_function(main);
    Ok(())
}

fn run_exec(
    m: &ir::Module,
    runs: &[RunLine],
    runner: &common::ExecRunner,
    tag: &str,
) -> Result<(), String> {
    let mut m = m.clone();
    add_driver(&mut m, runs)?;
    let artifact = common::compile(&m)?;
    let object = common::emit(&artifact)?;
    let out = common::link_and_run(runner, &[object], tag)?;
    match out.code {
        Some(0) => Ok(()),
        Some(k) if k >= 1 && (k as usize) <= runs.len() => {
            let run = &runs[k as usize - 1];
            Err(format!("line {}: @{}({}) returned the wrong value", run.line, run.func, join(&run.args)))
        }
        code => Err(format!("the program exited with {code:?}\n{}", out.stderr.trim())),
    }
}

fn check_file(test: &FileTest, rel: &str, report: &mut Report) {
    let parsed = common::catch(|| ir::parse_module(&test.text));
    let module = match parsed {
        Ok(Ok(m)) => m,
        Ok(Err(e)) => {
            report.check(|| format!("{rel}: parse"), Err(format!("{e:?}")));
            return;
        }
        Err(e) => {
            report.check(|| format!("{rel}: parse"), Err(e));
            return;
        }
    };
    report.check(|| format!("{rel}: verify"), ir::verify_module(&module).map_err(|e| format!("{e:?}")));

    // Text round trip: printing and parsing again gives the same text.
    let printed = format!("{module}");
    let text_round = match ir::parse_module(&printed) {
        Ok(again) => {
            let reprinted = format!("{again}");
            if reprinted == printed { Ok(()) } else { Err(first_difference(&printed, &reprinted)) }
        }
        Err(e) => Err(format!("the printed module doesn't parse: {e:?}")),
    };
    report.check(|| format!("{rel}: text round trip"), text_round);

    // Bitcode round trip.
    let bc_round = common::catch(|| match ir::decode_bitcode(&ir::encode_bitcode(&module)) {
        Ok(back) => {
            let again = format!("{back}");
            if again == printed { Ok(()) } else { Err(first_difference(&printed, &again)) }
        }
        Err(e) => Err(format!("decoding: {e:?}")),
    })
    .and_then(|r| r);
    report.check(|| format!("{rel}: bitcode round trip"), bc_round);

    check_pipeline(&module, &test.runs, &test.targets, &test.opts, &test.features, &test.after, rel, report);
}

/// Optimizes, compiles, emits and reads back `module` for each target and
/// level, and runs `runs` wherever this machine can.
fn check_pipeline(
    module: &ir::Module,
    runs: &[RunLine],
    targets: &[CpuTarget],
    opts: &[Opt],
    features: &[(String, String)],
    after: &[AfterCheck],
    rel: &str,
    report: &mut Report,
) {
    for target in targets {
        let mut variants = vec![(target.target, String::new())];
        for (prefix, flags) in features {
            if !target.name.starts_with(prefix.as_str()) {
                continue;
            }
            let mut t = target.target;
            if t.apply_feature_flags(flags) {
                variants.push((t, format!(" {flags}")));
            } else {
                report.check(|| format!("{rel} [{}]: features", target.name), Err(format!("unknown features `{flags}`")));
            }
        }
        for (t, flag_label) in variants {
        for &level in opts {
            let label = format!("{rel} [{}{flag_label} {:?}]", target.name, level);
            let child = jit_child_label();
            if child.as_deref().is_some_and(|c| c != label) {
                continue;
            }
            if report.stream {
                println!("{STEP}{label}");
            }
            let mut m = common::retarget(module, t);
            let optimized = common::catch(|| {
                opt::optimize_module(&mut m, level.level());
                m
            });
            let Ok(m) = optimized else {
                report.check(|| format!("{label}: optimize"), Err(optimized.err().unwrap()));
                continue;
            };
            if level != Opt::O0 && child.is_none() {
                report.check(
                    || format!("{label}: verify after optimizing"),
                    ir::verify_module(&m).map_err(|e| format!("{e:?}")),
                );
            }
            if child.is_none() {
                let printed = format!("{m}");
                for a in after.iter().filter(|a| a.level == level) {
                    report.check(|| format!("{label}: after {level:?}"), a.check(&printed));
                }
            }
            let artifact = match common::compile(&m) {
                Ok(a) => a,
                Err(e) => {
                    report.check(|| format!("{label}: compile"), Err(e));
                    continue;
                }
            };
            let object = match common::emit(&artifact) {
                Ok(o) => o,
                Err(e) => {
                    report.check(|| format!("{label}: emit object"), Err(e));
                    continue;
                }
            };
            if child.is_some() {
                // In a child process: just the JIT run, its result on stdout. The JIT gets its
                // own build, with emulated thread-locals.
                let result = common::compile_for_jit(&m).and_then(|jit_artifact| run_jit(&m, &jit_artifact, runs));
                match result {
                    Ok(()) => println!("{JIT_OK}"),
                    Err(e) => println!("{JIT_ERR}\n{e}"),
                }
                continue;
            }
            report.check(|| format!("{label}: read the object back"), read_back(&m, &object));

            if runs.is_empty() {
                continue;
            }
            if common::is_host(target) {
                report.jit_runs += 1;
                let entry = report.entry;
                report.check(|| format!("{label}: run in the JIT"), jit_in_child(entry, rel, &label));
            }
            if let Some(runner) = common::exec_runner(target) {
                report.exec_runs += 1;
                report.check(|| format!("{label}: run as an executable"), run_exec(&m, &runs, &runner, rel));
            }
        }
    }
    }
}

/// The object parses back, and defines every exported function.
fn read_back(m: &ir::Module, object: &[u8]) -> Result<(), String> {
    if m.target.arch == ir::Arch::M68k || m.target.arch == ir::Arch::SystemZ {
        // The reader handles little-endian ELF, Mach-O and COFF.
        return Ok(());
    }
    let art = common::catch(|| obsidian::ld::read_relocatable_object(object))?
        .ok_or_else(|| "the object reader doesn't recognize the object".to_string())?;
    let missing: Vec<&str> = m
        .functions
        .iter()
        .filter(|f| f.linkage == ir::Linkage::Export)
        .map(|f| f.name.as_str())
        .filter(|name| !art.symbols.iter().any(|s| s.name == *name && s.section.is_some()))
        .collect();
    if missing.is_empty() { Ok(()) } else { Err(format!("exported but not defined in the object: {}", missing.join(", "))) }
}

fn first_difference(a: &str, b: &str) -> String {
    for (i, (x, y)) in a.lines().zip(b.lines()).enumerate() {
        if x != y {
            return format!("line {}: printed `{x}`, then `{y}`", i + 1);
        }
    }
    format!("the texts differ in length ({} and {} lines)", a.lines().count(), b.lines().count())
}

#[test]
fn filetests() {
    common::with_big_stack(run_all);
}

/// How long one file may take before its process is killed and the file
/// reported as hung. Override with `FILETEST_TIMEOUT` (seconds).
fn file_timeout() -> std::time::Duration {
    let secs = std::env::var("FILETEST_TIMEOUT").ok().and_then(|s| s.parse().ok()).unwrap_or(120);
    std::time::Duration::from_secs(secs)
}

const FAILURE: &str = "filetest-failure: ";
const COUNTS: &str = "filetest-counts: ";
const STEP: &str = "filetest-step: ";

fn run_all() {
    let root = common::data_path("filetests");
    let mut files = vec![];
    collect(&root, &mut files);
    let rels: Vec<String> = files.iter().map(|p| p.strip_prefix(&root).unwrap().display().to_string()).collect();

    // In a child process: check the one file named, print the results.
    if let Ok(one) = std::env::var("FILETEST_ONE") {
        let mut report = Report { entry: "filetests", stream: jit_child_label().is_none(), ..Report::default() };
        let path = root.join(&one);
        match load(&path) {
            Ok(test) => check_file(&test, &one, &mut report),
            Err(e) => {
                report.check(|| format!("{one}: directives"), Err(e));
            }
        }
        if report.stream {
            println!("{COUNTS}{} {} {}", report.checks, report.jit_runs, report.exec_runs);
        }
        return;
    }

    // The parent: one child process per file, a few at a time, each with a
    // time limit, so a compiler hang or crash costs one file, not the run.
    let filter = std::env::var("FILETEST").ok();
    let todo: Vec<&String> = rels.iter().filter(|r| filter.as_deref().is_none_or(|f| r.contains(f))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).min(8);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(rel) = todo.get(i) else { break };
                let r = check_file_in_child(rel);
                results.lock().unwrap().push((i, r));
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|(i, _)| *i);
    let mut report = Report::default();
    for (_, r) in results {
        report.checks += r.checks;
        report.jit_runs += r.jit_runs;
        report.exec_runs += r.exec_runs;
        report.failures.extend(r.failures);
    }

    let host = common::host_target().map(|t| t.name).unwrap_or("none");
    let mut summary = String::new();
    let _ = writeln!(
        summary,
        "{} filetests, {} checks, {} JIT runs, {} executable runs (host target: {host})",
        todo.len(),
        report.checks,
        report.jit_runs,
        report.exec_runs
    );
    let runnable: Vec<&str> =
        common::cpu_targets().iter().filter(|t| common::exec_runner(t).is_some()).map(|t| t.name).collect();
    let _ = writeln!(summary, "targets this machine runs: {}", if runnable.is_empty() { "none".into() } else { runnable.join(", ") });
    println!("{summary}");
    if !report.failures.is_empty() {
        panic!("{} of {} checks failed:\n  {}", report.failures.len(), report.checks, report.failures.join("\n  "));
    }
}

/// Checks one file in a child process (this test binary again, told which
/// file by `FILETEST_ONE`) and collects what it printed.
fn check_file_in_child(rel: &str) -> Report {
    let mut report = Report::default();
    let child = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args(["filetests", "--exact", "--nocapture", "--test-threads=1", "-q"])
        .env("FILETEST_ONE", rel)
        .env_remove("FILETEST")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            report.check(|| format!("{rel}: start"), Err(e.to_string()));
            return report;
        }
    };
    // Read stdout on a thread, so a full pipe can't stall the child.
    let mut stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = std::io::Read::read_to_string(&mut stdout, &mut s);
        s
    });
    let started = std::time::Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if started.elapsed() > file_timeout() => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(_) => break None,
        }
    };
    let out = reader.join().unwrap_or_default();
    let mut counted = false;
    let mut last_step = None;
    for line in out.lines() {
        if let Some(step) = line.strip_prefix(STEP) {
            last_step = Some(step.to_string());
        }
        if let Some(f) = line.strip_prefix(FAILURE) {
            report.failures.push(f.replace("\\n", "\n"));
        } else if let Some(c) = line.strip_prefix(COUNTS) {
            let n: Vec<usize> = c.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if let [checks, jit, exec] = n[..] {
                report.checks += checks;
                report.jit_runs += jit;
                report.exec_runs += exec;
                counted = true;
            }
        }
    }
    match status {
        None => report.check(
            || last_step.clone().unwrap_or_else(|| rel.to_string()),
            Err(format!("timed out after {}s and was killed (a hang in the compiler?)", file_timeout().as_secs())),
        ),
        Some(st) if !counted => report.check(
            || last_step.clone().unwrap_or_else(|| rel.to_string()),
            Err(format!("the test process died ({st})")),
        ),
        _ => true,
    };
    report
}

// ---------------------------------------------------------------------------
// Cases built in Rust
// ---------------------------------------------------------------------------

#[path = "built/mod.rs"]
mod built;

/// A module built in Rust rather than read from a file: one too big to
/// write out, or generated.
pub struct Built {
    pub name: String,
    pub module: ir::Module,
    pub runs: Vec<RunLine>,
    pub opts: Vec<Opt>,
}

/// The built cases (see `tests/built/`), run through the same checks as the files.
#[test]
fn built_cases() {
    common::with_big_stack(|| {
        let mut report = Report { entry: "built_cases", ..Report::default() };
        let filter = std::env::var("FILETEST").ok();
        for case in built::cases() {
            let rel = format!("built/{}", case.name);
            if filter.as_deref().is_some_and(|f| !rel.contains(f)) {
                continue;
            }
            let Built { module, runs, opts, .. } = case;
            if jit_child_label().is_none() {
                report.check(|| format!("{rel}: verify"), ir::verify_module(&module).map_err(|e| format!("{e:?}")));
                // The parser numbers values in program order, so a built
                // module's text is only a fixed point after one round.
                let text_round = ir::parse_module(&format!("{module}"))
                    .map_err(|e| format!("the printed module doesn't parse: {e:?}"))
                    .and_then(|once| {
                        ir::verify_module(&once).map_err(|e| format!("the reparsed module doesn't verify: {e:?}"))?;
                        let printed = format!("{once}");
                        match ir::parse_module(&printed) {
                            Ok(twice) if format!("{twice}") == printed => Ok(()),
                            Ok(twice) => Err(first_difference(&printed, &format!("{twice}"))),
                            Err(e) => Err(format!("the reprinted module doesn't parse: {e:?}")),
                        }
                    });
                report.check(|| format!("{rel}: text round trip"), text_round);
                let bc = ir::decode_bitcode(&ir::encode_bitcode(&module)).map_err(|e| format!("{e:?}")).and_then(|back| {
                    if back.functions.iter().zip(&module.functions).all(|(a, b)| a.wide_aux == b.wide_aux) {
                        Ok(())
                    } else {
                        Err("the wide operand slots changed".into())
                    }
                });
                report.check(|| format!("{rel}: bitcode round trip"), bc);
            }
            check_pipeline(&module, &runs, &common::cpu_targets(), &opts, &[], &[], &rel, &mut report);
        }
        if jit_child_label().is_some() {
            return;
        }
        println!("{} checks, {} JIT runs, {} executable runs", report.checks, report.jit_runs, report.exec_runs);
        if !report.failures.is_empty() {
            panic!("{} of {} checks failed:\n  {}", report.failures.len(), report.checks, report.failures.join("\n  "));
        }
    });
}
