use serde::Serialize;
use std::ptr::null_mut;
use windows_sys::Win32::Foundation::NO_ERROR;
use windows_sys::Win32::NetworkManagement::IpHelper::{FreeMibTable, GetIfTable2, MIB_IF_ROW2, MIB_IF_TABLE2};

#[derive(Debug, Clone, Serialize)]
pub struct NetworkInterfaceDetail {
    pub name: String,
    pub description: String,
    pub bytes_sent_total: u64,
    pub bytes_received_total: u64,
    pub octets_in_per_sec: u64,
    pub octets_out_per_sec: u64,
    pub operational_status: u32,
    pub if_index: u32,
}

/// Converts a NUL-terminated (or full) UTF-16 slice to a `String`.
pub(crate) fn utf16_slice_to_string(slice: &[u16]) -> String {
    let len = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
    String::from_utf16_lossy(&slice[..len])
}

pub fn collect_network_diagnostics() -> Vec<NetworkInterfaceDetail> {
    let mut interfaces = Vec::new();
    let mut p_table: *mut MIB_IF_TABLE2 = null_mut();

    // SAFETY: `GetIfTable2` writes a valid `MIB_IF_TABLE2*` on `NO_ERROR`, which holds
    // `NumEntries` contiguous `MIB_IF_ROW2` elements in `Table`, and is released once via
    // `FreeMibTable` before returning.
    unsafe {
        if GetIfTable2(&mut p_table) != NO_ERROR || p_table.is_null() {
            return interfaces;
        }

        let count = (*p_table).NumEntries as usize;
        let rows_ptr = std::ptr::addr_of!((*p_table).Table).cast::<MIB_IF_ROW2>();
        interfaces.reserve(count);

        for i in 0..count {
            let row = &*rows_ptr.add(i);
            let alias = utf16_slice_to_string(&row.Alias);
            let description = utf16_slice_to_string(&row.Description);
            let name = if !alias.trim().is_empty() {
                alias
            } else if !description.trim().is_empty() {
                description.clone()
            } else {
                format!("Interface {}", row.InterfaceIndex)
            };

            interfaces.push(NetworkInterfaceDetail {
                name,
                description,
                bytes_sent_total: row.OutOctets,
                bytes_received_total: row.InOctets,
                octets_in_per_sec: 0,
                octets_out_per_sec: 0,
                operational_status: row.OperStatus as u32,
                if_index: row.InterfaceIndex,
            });
        }

        FreeMibTable(p_table.cast());
    }

    interfaces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf16_slice_to_string_handles_nul_full_and_empty() {
        let nul_terminated: Vec<u16> = "Ethernet 7\0trailing".encode_utf16().collect();
        assert_eq!(utf16_slice_to_string(&nul_terminated), "Ethernet 7");

        let full_without_nul: Vec<u16> = "Loopback".encode_utf16().collect();
        assert_eq!(utf16_slice_to_string(&full_without_nul), "Loopback");

        assert_eq!(utf16_slice_to_string(&[]), "");
        assert_eq!(utf16_slice_to_string(&[0, 65]), "");
    }

    #[test]
    fn test_collect_network_diagnostics_returns_real_adapter_names() {
        let interfaces = collect_network_diagnostics();
        assert!(
            !interfaces.is_empty(),
            "host should report at least one network interface"
        );
        assert!(
            interfaces.iter().any(|iface| !iface.name.starts_with("Interface ")),
            "expected GetIfTable2 Alias/Description names, got only fallback names"
        );
    }
}
