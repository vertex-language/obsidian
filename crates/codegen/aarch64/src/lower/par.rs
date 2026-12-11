//! Mapping over a module's functions, on several threads with the
//! `parallel` feature.

use alloc::vec::Vec;

/// Below this many instructions in all, threads cost more than they save.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_INSTS: usize = 20_000;

/// `f` applied to each of `items`, returned as `(item, result)` in `items`'
/// order. `weight` estimates an item's cost, to decide whether threads are
/// worth starting.
pub(crate) fn map<I: Copy + Sync, T: Send>(
    items: &[I],
    f: impl Fn(&I) -> T + Sync,
    weight: impl Fn(&I) -> usize,
) -> Vec<(I, T)> {
    #[cfg(feature = "parallel")]
    {
        let total: usize = items.iter().map(&weight).sum();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(items.len());
        if threads > 1 && total >= MIN_PARALLEL_INSTS {
            return map_threads(items, &f, threads);
        }
    }
    let _ = weight;
    items.iter().map(|i| (*i, f(i))).collect()
}

/// Each thread takes the next unclaimed item until none are left, so a few
/// large functions don't leave the other threads idle.
#[cfg(feature = "parallel")]
fn map_threads<I: Copy + Sync, T: Send>(items: &[I], f: &(impl Fn(&I) -> T + Sync), threads: usize) -> Vec<(I, T)> {
    use core::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<T>> = (0..items.len()).map(|_| None).collect();
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= items.len() {
                            break done;
                        }
                        done.push((i, f(&items[i])));
                    }
                })
            })
            .collect();
        for w in workers {
            match w.join() {
                Ok(done) => {
                    for (i, t) in done {
                        slots[i] = Some(t);
                    }
                }
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    });
    items.iter().zip(slots).map(|(i, t)| (*i, t.expect("every item was compiled"))).collect()
}
