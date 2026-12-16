//! Runs the test kernels on a real GPU, which need not be in this machine:
//!
//! 1. with `OBSIDIAN_AMDGPU_JOBS` naming a file, every kernel the simulator runs is appended to
//!    it, with its arguments and the buffers the simulator left;
//! 2. `tests_data/run_hip.py <file> --save <results>` runs them on an AMD GPU;
//! 3. with `OBSIDIAN_AMDGPU_RESULTS` naming the results, the same tests get the GPU's buffers
//!    instead of the simulator's, and judge those.
//!
//! Set `OBSIDIAN_AMDGPU_CPU` to the GPU's processor in steps 1 and 3.

extern crate std;

use std::collections::HashMap;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

use super::sim::{Arg, Memory};
use super::*;

/// Whether the tests judge what a GPU did.
pub(super) fn on_hardware() -> bool {
    std::env::var_os("OBSIDIAN_AMDGPU_RESULTS").is_some()
}

fn bytes(out: &mut Vec<u8>, b: &[u8]) {
    out.extend((b.len() as u32).to_le_bytes());
    out.extend(b);
}

/// One run of a kernel: what identifies it, and its arguments with the buffers before.
pub(super) struct Job {
    key: String,
    head: Vec<u8>,
    args: Vec<(u8, Vec<u8>)>,
}

/// The run that is about to happen; None when neither jobs nor results are wanted.
pub(super) fn before(l: &crate::Lowered, name: &str, args: &[Arg], groups: [u32; 3], size: [u32; 3], mem: &Memory) -> Option<Job> {
    if std::env::var_os("OBSIDIAN_AMDGPU_JOBS").is_none() && !on_hardware() {
        return None;
    }
    let mut head = Vec::new();
    bytes(&mut head, name.as_bytes());
    bytes(&mut head, &obsidian_hsaco::write(&l.object).expect("a code object"));
    groups.iter().chain(&size).chain(&[args.len() as u32]).for_each(|x| head.extend(x.to_le_bytes()));
    let args: Vec<(u8, Vec<u8>)> = args
        .iter()
        .map(|a| match a {
            Arg::Buffer(at) => (0, mem.get(*at).to_vec()),
            Arg::U16(x) => (1, x.to_le_bytes().to_vec()),
            Arg::U32(x) => (1, x.to_le_bytes().to_vec()),
            Arg::U64(x) => (1, x.to_le_bytes().to_vec()),
            Arg::U128(x) => (1, x.to_le_bytes().to_vec()),
            Arg::Group(n) => (2, n.to_le_bytes().to_vec()),
        })
        .collect();
    // FNV-1a.
    let all = head.iter().chain(args.iter().flat_map(|a| &a.1));
    let hash = all.fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    Some(Job { key: format!("{hash:016x}"), head, args })
}

/// The run is over: writes it out, or puts what the GPU made of it into `mem`.
pub(super) fn after(job: Option<Job>, args: &[Arg], mem: &mut Memory) -> Result<(), String> {
    let Some(job) = job else { return Ok(()) };
    let at: Vec<u64> = args.iter().filter_map(|a| if let Arg::Buffer(at) = a { Some(*at) } else { None }).collect();
    if on_hardware() {
        static RESULTS: OnceLock<HashMap<String, Vec<Vec<u8>>>> = OnceLock::new();
        let bufs = RESULTS.get_or_init(results).get(&job.key).ok_or("this kernel was not run on the GPU, or failed there")?;
        assert_eq!(bufs.len(), at.len());
        at.iter().zip(bufs).for_each(|(&at, b)| mem.put(at, b));
        return Ok(());
    }
    let mut out = b"JOB1".to_vec();
    let test = std::thread::current().name().map(String::from).unwrap_or_default();
    bytes(&mut out, format!("{} {test}", job.key).as_bytes());
    out.extend(&job.head);
    let mut buffer = at.iter();
    for (kind, data) in &job.args {
        out.push(*kind);
        bytes(&mut out, data);
        if *kind == 0 {
            bytes(&mut out, mem.get(*buffer.next().unwrap()));
        }
    }
    // (One write per job: tests run at the same time.)
    static FILE: Mutex<()> = Mutex::new(());
    let _one = FILE.lock();
    let path = std::env::var_os("OBSIDIAN_AMDGPU_JOBS").unwrap();
    let mut f = std::fs::OpenOptions::new().append(true).create(true).open(path).expect("the jobs file");
    f.write_all(&out).expect("writing a job");
    Ok(())
}

/// What `run_hip.py --save` wrote: per job a key, a count, and that many buffers.
fn results() -> HashMap<String, Vec<Vec<u8>>> {
    let file = std::fs::read(std::env::var_os("OBSIDIAN_AMDGPU_RESULTS").unwrap()).expect("the results");
    let mut rest = &*file;
    let mut take = |n: usize| {
        let (a, b) = rest.split_at(n);
        rest = b;
        a.to_vec()
    };
    let mut left = file.len();
    let mut out = HashMap::new();
    while left > 0 {
        let key = String::from_utf8(take(16)).expect("a key");
        let count = u32::from_le_bytes(take(4).try_into().unwrap());
        left -= 20;
        let bufs: Vec<Vec<u8>> = (0..count)
            .map(|_| {
                let n = u32::from_le_bytes(take(4).try_into().unwrap()) as usize;
                left -= 4 + n;
                take(n)
            })
            .collect();
        out.insert(key, bufs);
    }
    out
}
