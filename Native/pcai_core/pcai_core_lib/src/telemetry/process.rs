use serde::Serialize;
use std::collections::HashMap;
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
};
use windows_sys::Win32::System::ProcessStatus::*;
use windows_sys::Win32::System::Threading::*;

#[derive(Debug, Clone, Serialize)]
pub struct ProcessHistory {
    pub pid: u32,
    pub name: String,
    pub path: String,
    pub working_set_kb: u64,
    pub peak_working_set_kb: u64,
    pub page_file_usage_kb: u64,
    pub memory_mb: f64,
    /// Single-sample telemetry does not compute delta CPU usage; use `performance::process` for interval CPU%.
    pub cpu_percent: f64,
    pub threads: u32,
    pub handles: u32,
    pub io_read_bytes: u64,
    pub io_write_bytes: u64,
}

/// Decodes a NUL-terminated UTF-16 `szExeFile` buffer into a `String`.
pub(crate) fn extract_exe_name(buf: &[u16]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len])
}

/// Captures `(thread_count, exe_name)` for every running process in a single ToolHelp32 snapshot.
fn snapshot_process_threads() -> HashMap<u32, (u32, String)> {
    let mut map = HashMap::new();
    // SAFETY: `CreateToolhelp32Snapshot` returns `INVALID_HANDLE_VALUE` or a valid handle closed via
    // `CloseHandle`. `PROCESSENTRY32W.dwSize` is initialized before calling `Process32FirstW`.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE {
            return map;
        }

        let mut entry: PROCESSENTRY32W = std::mem::zeroed();
        entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;

        if Process32FirstW(snap, &mut entry) != 0 {
            loop {
                map.insert(
                    entry.th32ProcessID,
                    (entry.cntThreads, extract_exe_name(&entry.szExeFile)),
                );
                if Process32NextW(snap, &mut entry) == 0 {
                    break;
                }
            }
        }

        CloseHandle(snap);
    }
    map
}

pub fn collect_process_telemetry() -> Vec<ProcessHistory> {
    let mut results = Vec::new();
    let thread_map = snapshot_process_threads();
    let mut pids = [0u32; 2048];
    let mut bytes_returned = 0;

    // SAFETY: `pids` is sized by `size_of_val(&pids)`, `OpenProcess` handles are checked non-null
    // before querying image/memory/IO/handle info into initialized stack buffers, and always closed.
    unsafe {
        if EnumProcesses(
            pids.as_mut_ptr(),
            std::mem::size_of_val(&pids) as u32,
            &mut bytes_returned,
        ) != 0
        {
            let count = (bytes_returned as usize / std::mem::size_of::<u32>()).min(pids.len());
            for &pid in &pids[..count] {
                if pid == 0 {
                    continue;
                }

                let (threads, snap_name) = thread_map
                    .get(&pid)
                    .map(|(t, n)| (*t, n.clone()))
                    .unwrap_or((0, String::from("Unknown")));

                let mut handle = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, pid);
                if handle.is_null() {
                    handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
                }

                if !handle.is_null() {
                    let mut path_buf = [0u16; 512];
                    let mut full_path = String::from("N/A");
                    let mut process_name = snap_name;

                    let mut size = path_buf.len() as u32;
                    if QueryFullProcessImageNameW(handle, 0, path_buf.as_mut_ptr(), &mut size) != 0 {
                        full_path = String::from_utf16_lossy(&path_buf[..size as usize]);
                        if let Some(file_name) = std::path::Path::new(&full_path).file_name().and_then(|s| s.to_str()) {
                            process_name = file_name.to_string();
                        }
                    }

                    let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
                    counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;

                    let mut io_counters: IO_COUNTERS = std::mem::zeroed();
                    let mut handle_count = 0;
                    GetProcessHandleCount(handle, &mut handle_count);

                    let has_mem = GetProcessMemoryInfo(
                        handle,
                        &mut counters,
                        std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                    ) != 0;
                    let has_io = GetProcessIoCounters(handle, &mut io_counters) != 0;

                    if has_mem || has_io || threads > 0 {
                        results.push(ProcessHistory {
                            pid,
                            name: process_name,
                            path: full_path,
                            working_set_kb: (counters.WorkingSetSize / 1024) as u64,
                            peak_working_set_kb: (counters.PeakWorkingSetSize / 1024) as u64,
                            page_file_usage_kb: (counters.PagefileUsage / 1024) as u64,
                            memory_mb: (counters.WorkingSetSize as f64) / 1024.0 / 1024.0,
                            cpu_percent: 0.0,
                            threads,
                            handles: handle_count,
                            io_read_bytes: io_counters.ReadTransferCount,
                            io_write_bytes: io_counters.WriteTransferCount,
                        });
                    }
                    CloseHandle(handle);
                }
            }
        }
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_exe_name_handles_nul_full_and_empty() {
        let nul: Vec<u16> = "pwsh.exe\0garbage".encode_utf16().collect();
        assert_eq!(extract_exe_name(&nul), "pwsh.exe");

        let full: Vec<u16> = "rust".encode_utf16().collect();
        assert_eq!(extract_exe_name(&full), "rust");

        assert_eq!(extract_exe_name(&[]), "");
        assert_eq!(extract_exe_name(&[0, 65]), "");
    }

    #[test]
    fn test_collect_process_telemetry_reports_current_process_with_threads() {
        let my_pid = std::process::id();
        let rows = collect_process_telemetry();
        let me = rows
            .iter()
            .find(|r| r.pid == my_pid)
            .expect("current process must appear in process telemetry");
        assert!(me.threads >= 1, "expected >=1 thread for PID {my_pid}");
        assert!(!me.name.is_empty() && me.name != "Unknown");
        assert!(me.working_set_kb > 0, "expected positive working set for PID {my_pid}");
    }
}
