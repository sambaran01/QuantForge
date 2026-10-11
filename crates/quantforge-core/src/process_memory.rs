//! Sampled simultaneous working set of the orchestrator and its descendants.

use serde::{Deserialize, Serialize};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

const SAMPLE_INTERVAL: Duration = Duration::from_millis(25);

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProcessTreeMemory {
    pub metric: String,
    pub peak_simultaneous_working_set_bytes: u64,
    pub sample_count: u64,
    pub sample_interval_ms: u64,
    pub max_process_count: usize,
    pub incomplete_sample_count: u64,
}

pub struct ProcessTreeMonitor {
    stop: Arc<AtomicBool>,
    thread: JoinHandle<ProcessTreeMemory>,
}

impl ProcessTreeMonitor {
    pub fn start() -> io::Result<Self> {
        let root = std::process::id();
        let first = platform::sample(root)?;
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let thread = thread::Builder::new()
            .name("quantforge-process-memory".into())
            .spawn(move || {
                let mut result = ProcessTreeMemory {
                    metric: "sampled_simultaneous_process_tree_working_set".into(),
                    peak_simultaneous_working_set_bytes: 0,
                    sample_count: 0,
                    sample_interval_ms: SAMPLE_INTERVAL.as_millis() as u64,
                    max_process_count: 0,
                    incomplete_sample_count: 0,
                };
                result.observe(first);
                while !thread_stop.load(Ordering::Acquire) {
                    thread::sleep(SAMPLE_INTERVAL);
                    match platform::sample(root) {
                        Ok(sample) => result.observe(sample),
                        Err(_) => result.incomplete_sample_count += 1,
                    }
                }
                result
            })?;
        Ok(Self { stop, thread })
    }

    pub fn finish(self) -> io::Result<ProcessTreeMemory> {
        self.stop.store(true, Ordering::Release);
        self.thread
            .join()
            .map_err(|_| io::Error::other("process memory sampler panicked"))
    }
}

impl ProcessTreeMemory {
    fn observe(&mut self, sample: Sample) {
        self.sample_count += 1;
        self.peak_simultaneous_working_set_bytes = self
            .peak_simultaneous_working_set_bytes
            .max(sample.working_set_bytes);
        self.max_process_count = self.max_process_count.max(sample.process_count);
        if sample.incomplete {
            self.incomplete_sample_count += 1;
        }
    }
}

struct Sample {
    working_set_bytes: u64,
    process_count: usize,
    incomplete: bool,
}

#[cfg(not(windows))]
mod platform {
    use super::Sample;
    use std::io;

    pub(super) fn sample(_root: u32) -> io::Result<Sample> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "process-tree working-set sampling is supported on Windows only",
        ))
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod platform {
    use super::Sample;
    use std::collections::HashSet;
    use std::io;
    use std::mem::{size_of, zeroed};

    type Handle = *mut std::ffi::c_void;
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_VM_READ: u32 = 0x0010;

    #[repr(C)]
    struct ProcessEntry {
        size: u32,
        usage: u32,
        pid: u32,
        heap: usize,
        module_id: u32,
        threads: u32,
        parent_pid: u32,
        priority: i32,
        flags: u32,
        exe: [u16; 260],
    }

    #[repr(C)]
    struct ProcessMemoryCounters {
        size: u32,
        faults: u32,
        peak_working_set: usize,
        working_set: usize,
        peak_paged_pool: usize,
        paged_pool: usize,
        peak_nonpaged_pool: usize,
        nonpaged_pool: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> Handle;
        fn Process32FirstW(snapshot: Handle, entry: *mut ProcessEntry) -> i32;
        fn Process32NextW(snapshot: Handle, entry: *mut ProcessEntry) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
        fn CloseHandle(handle: Handle) -> i32;
    }
    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: Handle,
            counters: *mut ProcessMemoryCounters,
            size: u32,
        ) -> i32;
    }

    pub(super) fn sample(root: u32) -> io::Result<Sample> {
        // SAFETY: the snapshot handle is checked and closed; entries have the Win32 layout.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snapshot as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            let mut entry: ProcessEntry = zeroed();
            entry.size = size_of::<ProcessEntry>() as u32;
            let mut pairs = Vec::new();
            if Process32FirstW(snapshot, &mut entry) == 0 {
                let error = io::Error::last_os_error();
                CloseHandle(snapshot);
                return Err(error);
            }
            loop {
                pairs.push((entry.pid, entry.parent_pid));
                if Process32NextW(snapshot, &mut entry) == 0 {
                    break;
                }
            }
            CloseHandle(snapshot);
            let mut descendants = HashSet::from([root]);
            loop {
                let mut changed = false;
                for &(pid, parent) in &pairs {
                    if descendants.contains(&parent) && descendants.insert(pid) {
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            let mut total = 0_u64;
            let mut count = 0;
            let mut incomplete = false;
            for pid in descendants {
                let handle =
                    OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, 0, pid);
                if handle.is_null() {
                    incomplete = true;
                    continue;
                }
                let mut counters: ProcessMemoryCounters = zeroed();
                counters.size = size_of::<ProcessMemoryCounters>() as u32;
                let success = GetProcessMemoryInfo(handle, &mut counters, counters.size);
                CloseHandle(handle);
                if success == 0 {
                    incomplete = true;
                } else {
                    total = total.saturating_add(counters.working_set as u64);
                    count += 1;
                }
            }
            if count == 0 {
                return Err(io::Error::other("could not read process working set"));
            }
            Ok(Sample {
                working_set_bytes: total,
                process_count: count,
                incomplete,
            })
        }
    }
}
