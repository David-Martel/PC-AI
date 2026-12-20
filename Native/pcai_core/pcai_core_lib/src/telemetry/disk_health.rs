use serde::Serialize;
use std::ffi::CString;
use std::ptr::null_mut;
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Storage::FileSystem::*;
use windows_sys::Win32::System::IO::DeviceIoControl;

const IOCTL_SMART_GET_VERSION: u32 = 0x0007_4080;
const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
const IOCTL_STORAGE_PREDICT_FAILURE: u32 = 0x002D_1100;

#[repr(C)]
struct StoragePropertyQuery {
    property_id: u32,
    query_type: u32,
    additional_parameters: [u8; 1],
}

#[derive(Debug, Clone, Serialize)]
pub struct DiskHealthDetail {
    pub device_id: String,
    pub model: String,
    pub serial_number: String,
    pub status: String,
    pub smart_capable: bool,
    pub smart_status_ok: Option<bool>,
    pub health_data_available: bool,
    pub health_source: String,
    pub severity: String,
}

fn read_cstr_at(buf: &[u8], offset: u32) -> Option<String> {
    if offset == 0 {
        return None;
    }
    let idx = offset as usize;
    if idx >= buf.len() {
        return None;
    }
    let slice = &buf[idx..];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let text = String::from_utf8_lossy(&slice[..end]).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// Parses a `STORAGE_DEVICE_DESCRIPTOR` returned by `IOCTL_STORAGE_QUERY_PROPERTY`.
///
/// Field byte offsets in `STORAGE_DEVICE_DESCRIPTOR`:
/// - `12..16`: `VendorIdOffset` (u32 LE)
/// - `16..20`: `ProductIdOffset` (u32 LE)
/// - `24..28`: `SerialNumberOffset` (u32 LE)
pub(crate) fn parse_storage_device_descriptor(buf: &[u8]) -> (Option<String>, Option<String>) {
    if buf.len() < 28 {
        return (None, None);
    }
    let vendor_off = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    let product_off = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let serial_off = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);

    let vendor = read_cstr_at(buf, vendor_off);
    let product = read_cstr_at(buf, product_off);
    let model = match (vendor, product) {
        (Some(v), Some(p)) if p.to_ascii_lowercase().starts_with(&v.to_ascii_lowercase()) => Some(p),
        (Some(v), Some(p)) => Some(format!("{v} {p}")),
        (None, Some(p)) => Some(p),
        (Some(v), None) => Some(v),
        (None, None) => None,
    };
    let serial = read_cstr_at(buf, serial_off);
    (model, serial)
}

/// Applies the measured `PredictFailure` value from `IOCTL_STORAGE_PREDICT_FAILURE`.
///
/// Callers must invoke this ONLY when `DeviceIoControl(IOCTL_STORAGE_PREDICT_FAILURE)`
/// succeeded and returned at least 4 bytes.
pub(crate) fn apply_predict_failure(detail: &mut DiskHealthDetail, predict_failure: u32) {
    let ok = predict_failure == 0;
    detail.health_data_available = true;
    detail.smart_status_ok = Some(ok);
    detail.status = if ok { "OK".to_string() } else { "Pred Fail".to_string() };
    detail.severity = if ok { "OK".to_string() } else { "Critical".to_string() };
    detail.health_source = "IOCTL_STORAGE_PREDICT_FAILURE".to_string();
}

pub fn collect_disk_health() -> Vec<DiskHealthDetail> {
    let mut disks = Vec::new();

    for i in 0..16 {
        let device_path = format!("\\\\.\\PhysicalDrive{}", i);
        let c_path = match CString::new(device_path.clone()) {
            Ok(s) => s,
            Err(_) => continue,
        };

        // SAFETY: `c_path` is a NUL-terminated device path, all IOCTL buffers and `bytes_returned`
        // are valid stack buffers with explicit lengths, and `CloseHandle` closes `h_device` before continuing.
        unsafe {
            let mut h_device = CreateFileA(
                c_path.as_ptr() as *const u8,
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                null_mut(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                null_mut(),
            );
            let mut has_read_access = true;
            if h_device == INVALID_HANDLE_VALUE {
                // Retry with zero access for non-elevated read-only storage descriptor metadata.
                h_device = CreateFileA(
                    c_path.as_ptr() as *const u8,
                    0,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    null_mut(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    null_mut(),
                );
                has_read_access = false;
            }
            if h_device == INVALID_HANDLE_VALUE {
                continue;
            }

            let mut detail = DiskHealthDetail {
                device_id: device_path,
                model: "Unknown".to_string(),
                serial_number: "Unknown".to_string(),
                status: "Unknown".to_string(),
                smart_capable: false,
                smart_status_ok: None,
                health_data_available: false,
                health_source: "SMART_GET_VERSION capability probe only".to_string(),
                severity: "Unknown".to_string(),
            };

            let query = StoragePropertyQuery {
                property_id: 0, // StorageDeviceProperty
                query_type: 0,  // PropertyStandardQuery
                additional_parameters: [0],
            };
            let mut desc_buf = [0u8; 1024];
            let mut bytes_returned: u32 = 0;
            if DeviceIoControl(
                h_device,
                IOCTL_STORAGE_QUERY_PROPERTY,
                (&query as *const StoragePropertyQuery).cast(),
                std::mem::size_of::<StoragePropertyQuery>() as u32,
                desc_buf.as_mut_ptr().cast(),
                desc_buf.len() as u32,
                &mut bytes_returned,
                null_mut(),
            ) != 0
            {
                let valid_len = (bytes_returned as usize).min(desc_buf.len());
                let (model, serial) = parse_storage_device_descriptor(&desc_buf[..valid_len]);
                if let Some(m) = model {
                    detail.model = m;
                }
                if let Some(s) = serial {
                    detail.serial_number = s;
                }
            }

            if has_read_access {
                let mut smart_version = [0u8; 1024];
                bytes_returned = 0;
                if DeviceIoControl(
                    h_device,
                    IOCTL_SMART_GET_VERSION,
                    null_mut(),
                    0,
                    smart_version.as_mut_ptr().cast(),
                    smart_version.len() as u32,
                    &mut bytes_returned,
                    null_mut(),
                ) != 0
                {
                    detail.smart_capable = true;
                }

                // STORAGE_PREDICT_FAILURE is a 4-byte PredictFailure flag followed by 512 bytes of vendor data.
                let mut predict_buf = [0u8; 516];
                bytes_returned = 0;
                if DeviceIoControl(
                    h_device,
                    IOCTL_STORAGE_PREDICT_FAILURE,
                    null_mut(),
                    0,
                    predict_buf.as_mut_ptr().cast(),
                    predict_buf.len() as u32,
                    &mut bytes_returned,
                    null_mut(),
                ) != 0
                    && bytes_returned >= 4
                {
                    let predict_failure =
                        u32::from_le_bytes([predict_buf[0], predict_buf[1], predict_buf[2], predict_buf[3]]);
                    apply_predict_failure(&mut detail, predict_failure);
                }
            }

            disks.push(detail);
            CloseHandle(h_device);
        }
    }

    disks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disk_health_detail_serialization() {
        let detail = DiskHealthDetail {
            device_id: "\\\\.\\PhysicalDrive0".to_string(),
            model: "Samsung SSD 980 PRO 1TB".to_string(),
            serial_number: "S5GXNF0R123456".to_string(),
            status: "OK".to_string(),
            smart_capable: true,
            smart_status_ok: Some(true),
            health_data_available: true,
            health_source: "Test fixture: measured SMART status".to_string(),
            severity: "OK".to_string(),
        };

        let json = serde_json::to_string(&detail).expect("Should serialize");
        assert!(json.contains("\"model\":\"Samsung SSD 980 PRO 1TB\""));
        assert!(json.contains("\"smart_capable\":true"));
    }

    #[test]
    fn capability_does_not_establish_health() {
        let detail = DiskHealthDetail {
            device_id: "\\\\.\\PhysicalDrive0".into(),
            model: "Unknown".into(),
            serial_number: "Unknown".into(),
            status: "Unknown".into(),
            smart_capable: true,
            smart_status_ok: None,
            health_data_available: false,
            health_source: "SMART_GET_VERSION capability probe only".into(),
            severity: "Unknown".into(),
        };
        let value = serde_json::to_value(detail).expect("Capability probe serialization");
        assert!(value["smart_status_ok"].is_null());
        assert_eq!(value["status"], "Unknown");
        assert_eq!(value["health_data_available"], false);
    }

    #[test]
    fn test_parse_storage_device_descriptor_valid_and_oob_controls() {
        let mut buf = vec![0u8; 96];
        let vendor = b"Samsung\0";
        let product = b"SSD 990 PRO 2TB\0";
        let serial = b"S73VNJ0X123456 \0";

        let v_off = 32usize;
        let p_off = 48usize;
        let s_off = 72usize;
        buf[12..16].copy_from_slice(&(v_off as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&(p_off as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&(s_off as u32).to_le_bytes());
        buf[v_off..v_off + vendor.len()].copy_from_slice(vendor);
        buf[p_off..p_off + product.len()].copy_from_slice(product);
        buf[s_off..s_off + serial.len()].copy_from_slice(serial);

        let (model, ser) = parse_storage_device_descriptor(&buf);
        assert_eq!(model.as_deref(), Some("Samsung SSD 990 PRO 2TB"));
        assert_eq!(ser.as_deref(), Some("S73VNJ0X123456"));

        // Truncated buffer and out-of-bounds offsets must return None cleanly.
        assert_eq!(parse_storage_device_descriptor(&[0u8; 12]), (None, None));
        let mut oob = vec![0u8; 32];
        oob[12..16].copy_from_slice(&999u32.to_le_bytes());
        oob[16..20].copy_from_slice(&500u32.to_le_bytes());
        oob[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(parse_storage_device_descriptor(&oob), (None, None));
    }

    #[test]
    fn test_apply_predict_failure_sets_measured_provenance() {
        let mut ok_disk = DiskHealthDetail {
            device_id: "\\\\.\\PhysicalDrive0".into(),
            model: "Unknown".into(),
            serial_number: "Unknown".into(),
            status: "Unknown".into(),
            smart_capable: true,
            smart_status_ok: None,
            health_data_available: false,
            health_source: "SMART_GET_VERSION capability probe only".into(),
            severity: "Unknown".into(),
        };
        apply_predict_failure(&mut ok_disk, 0);
        assert_eq!(ok_disk.smart_status_ok, Some(true));
        assert!(ok_disk.health_data_available);
        assert_eq!(ok_disk.status, "OK");
        assert_eq!(ok_disk.severity, "OK");
        assert_eq!(ok_disk.health_source, "IOCTL_STORAGE_PREDICT_FAILURE");

        let mut bad_disk = ok_disk.clone();
        apply_predict_failure(&mut bad_disk, 1);
        assert_eq!(bad_disk.smart_status_ok, Some(false));
        assert!(bad_disk.health_data_available);
        assert_eq!(bad_disk.status, "Pred Fail");
        assert_eq!(bad_disk.severity, "Critical");
        assert_eq!(bad_disk.health_source, "IOCTL_STORAGE_PREDICT_FAILURE");
    }
}
