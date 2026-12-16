//! The waits and cache invalidates around every atomic order, compared with `llc`'s.
//! `tests_data/gen_orders.py` writes both files.

use std::collections::BTreeMap;

use alloc::vec;

use super::*;

pub(super) const ORDERS: &str = include_str!("../../tests_data/orders.obs");

/// Per kernel, its memory operations in order: each access by name, waits that follow each
/// other as one, with what they wait for.
fn sequences(asm: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let (mut name, mut ops) = (String::new(), Vec::<String>::new());
    let mut waits = std::collections::BTreeSet::new();
    for l in asm.lines() {
        let l = l.split(';').next().unwrap().trim();
        if let Some(n) = l.strip_suffix(':').filter(|n| !n.starts_with('.') && n.contains('_') && !n.contains('$')) {
            name = String::from(n);
            ops.clear();
            waits.clear();
        } else if l.starts_with("s_waitcnt_vscnt") {
            waits.insert("stores");
        } else if l.starts_with("s_wait_storecnt") {
            waits.insert("stores");
            waits.extend(l.contains("dscnt").then_some("lds"));
        } else if let Some(n) = l.strip_prefix("s_wait_loadcnt ") {
            waits.insert(if n == "0x0" { "loads" } else { "older loads" });
        } else if l == "s_wait_dscnt 0x0" {
            waits.insert("lds");
        } else if l == "s_wait_loadcnt_dscnt 0x0" {
            waits.extend(["loads", "lds"]);
        } else if l.starts_with("s_waitcnt ") {
            waits.extend([("vmcnt(0)", "loads"), ("lgkmcnt(0)", "lds")].iter().filter(|w| l.contains(w.0)).map(|w| w.1));
        } else if ["global_", "ds_", "flat_", "buffer_", "s_barrier", "s_endpgm"].iter().any(|p| l.starts_with(p)) {
            if !waits.is_empty() {
                ops.push(format!("wait({})", waits.iter().copied().collect::<Vec<_>>().join(" ")));
                waits.clear();
            }
            let op = l.split_whitespace().next().unwrap();
            let how: String = l.split(' ').filter(|w| matches!(*w, "glc" | "sc0" | "sc1" | "nt") || w.contains("th:") || w.contains("scope:")).map(|w| format!(" {w}")).collect();
            ops.push(String::from(op) + &how);
            if op == "s_endpgm" {
                // First come three accesses to have something pending, in whatever order.
                let mut setup = if ops.iter().any(|o| o == "ds_write_b32") {
                    vec!["ds_write_b32", "global_load_dword", "global_store_dword"]
                } else {
                    vec!["ds_store_b32", "global_load_b32", "global_store_b32"]
                };
                let n = ops.iter().position(|o| {
                    setup.retain(|s| s != o);
                    setup.is_empty()
                });
                ops.drain(..=n.unwrap());
                out.insert(name.clone(), ops.join(", "));
            }
        }
    }
    out
}

#[test]
fn orders_match_llc() {
    each_cpu(|cpu| {
        compare(match cpu {
            "gfx1100" => include_str!("../../tests_data/orders.s"),
            "gfx942" => include_str!("../../tests_data/orders_gfx942.s"),
            _ => include_str!("../../tests_data/orders_gfx12.s"),
        })
    });
}

fn compare(llc: &str) {
    let ours = sequences(&lower(ORDERS).asm);
    let llc = sequences(llc);
    assert_eq!(ours.len(), llc.len());
    let bad: Vec<String> = llc.iter().filter(|(k, v)| ours.get(*k) != Some(*v)).map(|(k, v)| format!("{k}\n  llc  {v}\n  ours {}", ours[k])).collect();
    assert!(bad.is_empty(), "{} of {} differ:\n{}", bad.len(), llc.len(), bad.join("\n"));
}
