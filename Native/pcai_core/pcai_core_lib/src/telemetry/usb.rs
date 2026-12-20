use serde::Serialize;
use std::ptr::null_mut;
use windows_sys::core::GUID;
use windows_sys::Win32::Devices::DeviceAndDriverInstallation::*;
use windows_sys::Win32::Foundation::*;

#[derive(Debug, Clone, Serialize)]
pub struct UsbDeviceDetail {
    pub name: String,
    pub hardware_id: String,
    pub manufacturer: String,
    pub driver_version: String,
    pub driver_date: String,
    pub install_date: String,
    pub status: String,
    pub config_error_code: u32,
    pub error_summary: String,
    pub help_url: String,
}

/// Returns `true` if a PnP device belongs to a USB enumerator or carries a `USB\` hardware ID.
pub(crate) fn is_usb_device(enumerator: &str, hardware_id: &str) -> bool {
    let enum_upper = enumerator.to_ascii_uppercase();
    let hwid_upper = hardware_id.to_ascii_uppercase();
    enum_upper == "USB" || enum_upper == "USBVIDEO" || enum_upper.contains("USB") || hwid_upper.starts_with("USB\\")
}

pub fn collect_usb_diagnostics() -> Vec<UsbDeviceDetail> {
    let mut devices = Vec::new();

    // SAFETY: `SetupDiGetClassDevsW` returns `INVALID_HANDLE_VALUE` or a valid `HDEVINFO`; `dev_info_data`
    // has `cbSize` set, all queried properties pass valid handles, and `SetupDiDestroyDeviceInfoList` frees `h_dev_info`.
    unsafe {
        // Use DIGCF_ALLCLASSES to see all devices, then filter for USB enumerator.
        // This catches disabled and child devices that DIGCF_DEVICEINTERFACE might miss.
        let h_dev_info = SetupDiGetClassDevsW(null_mut(), null_mut(), null_mut(), DIGCF_PRESENT | DIGCF_ALLCLASSES);

        if h_dev_info == INVALID_HANDLE_VALUE as isize {
            return devices;
        }

        let mut dev_info_data = SP_DEVINFO_DATA {
            cbSize: std::mem::size_of::<SP_DEVINFO_DATA>() as u32,
            ClassGuid: GUID {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            },
            DevInst: 0,
            Reserved: 0,
        };

        let mut i = 0;
        while SetupDiEnumDeviceInfo(h_dev_info, i, &mut dev_info_data) != 0 {
            let enumerator = get_device_property(h_dev_info, &mut dev_info_data, SPDRP_ENUMERATOR_NAME);
            let hardware_id = get_device_property(h_dev_info, &mut dev_info_data, SPDRP_HARDWAREID);

            if !is_usb_device(&enumerator, &hardware_id) {
                i += 1;
                continue;
            }

            let (drv_ver, drv_date, _drv_provider) = super::pnp::get_driver_metadata(h_dev_info, &mut dev_info_data);

            let mut detail = UsbDeviceDetail {
                name: "Unknown".to_string(),
                hardware_id,
                manufacturer: "Unknown".to_string(),
                driver_version: if drv_ver.is_empty() {
                    "Unknown".to_string()
                } else {
                    drv_ver
                },
                driver_date: if drv_date.is_empty() {
                    "Unknown".to_string()
                } else {
                    drv_date
                },
                install_date: "Unknown".to_string(),
                status: "Unknown".to_string(),
                config_error_code: 0,
                error_summary: "".to_string(),
                help_url: "".to_string(),
            };

            detail.name = get_device_property(h_dev_info, &mut dev_info_data, SPDRP_FRIENDLYNAME);
            if detail.name == "Unknown" {
                detail.name = get_device_property(h_dev_info, &mut dev_info_data, SPDRP_DEVICEDESC);
            }

            detail.manufacturer = get_device_property(h_dev_info, &mut dev_info_data, SPDRP_MFG);

            let mut status: u32 = 0;
            let mut problem_code: u32 = 0;
            if CM_Get_DevNode_Status(&mut status, &mut problem_code, dev_info_data.DevInst, 0) == 0 {
                detail.config_error_code = problem_code;

                if let Some(info) = super::device_codes::get_problem_info(problem_code) {
                    detail.status = format!("Error: {}", info.short_description);
                    detail.error_summary = info.help_summary.to_string();
                    detail.help_url = info.help_url.to_string();
                } else {
                    detail.status = if problem_code == 0 {
                        "OK".to_string()
                    } else {
                        format!("Error {}", problem_code)
                    };
                }
            }

            devices.push(detail);
            i += 1;
        }

        SetupDiDestroyDeviceInfoList(h_dev_info);
    }

    devices
}

unsafe fn get_device_property(h_dev_info: HDEVINFO, dev_info_data: *mut SP_DEVINFO_DATA, property: u32) -> String {
    let mut buffer = [0u16; 512];
    let mut required_size = 0;
    // SAFETY: Caller guarantees `h_dev_info` and `dev_info_data` are valid; `buffer` has `buffer.len() * 2`
    // writable bytes and `required_size` is a valid out-pointer.
    let ok = unsafe {
        SetupDiGetDeviceRegistryPropertyW(
            h_dev_info,
            dev_info_data,
            property,
            null_mut(),
            buffer.as_mut_ptr() as *mut u8,
            (buffer.len() * 2) as u32,
            &mut required_size,
        )
    };
    if ok != 0 {
        let len = (0..buffer.len()).find(|&i| buffer[i] == 0).unwrap_or(buffer.len());
        String::from_utf16_lossy(&buffer[..len])
    } else {
        "Unknown".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_usb_device_accepts_usb_and_rejects_hdaudio() {
        assert!(is_usb_device("USB", r"USB\VID_8087&PID_0033"));
        assert!(is_usb_device("USBVIDEO", r"USB\VID_04F2&PID_B751&MI_00"));
        assert!(is_usb_device("USBSTOR", r"USBSTOR\Disk&Ven_SanDisk"));
        assert!(is_usb_device("Unknown", r"usb\vid_1234&pid_5678"));
        assert!(!is_usb_device("HDAUDIO", r"HDAUDIO\FUNC_01&VEN_10DE&DEV_00A4"));
        assert!(!is_usb_device("PCI", r"PCI\VEN_10DE&DEV_28E0"));
    }
}
