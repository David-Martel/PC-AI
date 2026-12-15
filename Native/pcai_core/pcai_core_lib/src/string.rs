//! String buffer utilities for FFI.
use crate::error::PcaiStatus;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;

#[repr(C)]
#[derive(Debug)]
pub struct PcaiStringBuffer {
    pub status: PcaiStatus,
    pub data: *mut c_char,
    pub length: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct PcaiByteBuffer {
    pub status: PcaiStatus,
    pub data: *mut u8,
    pub length: usize,
}

impl PcaiStringBuffer {
    pub fn from_string(s: &str) -> Self {
        match CString::new(s) {
            Ok(c_string) => {
                let len = c_string.as_bytes().len();
                Self {
                    status: PcaiStatus::Success,
                    data: c_string.into_raw(),
                    length: len,
                }
            }
            Err(_) => Self::error(PcaiStatus::InvalidUtf8),
        }
    }
    pub fn error(status: PcaiStatus) -> Self {
        Self {
            status,
            data: std::ptr::null_mut(),
            length: 0,
        }
    }
    pub fn null() -> Self {
        Self {
            status: PcaiStatus::NullPointer,
            data: std::ptr::null_mut(),
            length: 0,
        }
    }
    pub fn is_valid(&self) -> bool {
        self.status.is_success() && !self.data.is_null()
    }
}

impl Default for PcaiStringBuffer {
    fn default() -> Self {
        Self::null()
    }
}

impl PcaiByteBuffer {
    pub fn from_vec(data: Vec<u8>) -> Self {
        // The C ABI carries the length. A boxed slice has no separate capacity.
        let bytes = data.into_boxed_slice();
        let length = bytes.len();
        Self {
            status: PcaiStatus::Success,
            data: Box::into_raw(bytes).cast::<u8>(),
            length,
        }
    }

    pub fn error(status: PcaiStatus) -> Self {
        Self {
            status,
            data: std::ptr::null_mut(),
            length: 0,
        }
    }

    pub fn null() -> Self {
        Self::error(PcaiStatus::NullPointer)
    }

    pub fn is_valid(&self) -> bool {
        self.status.is_success() && !self.data.is_null()
    }
}

impl Default for PcaiByteBuffer {
    fn default() -> Self {
        Self::null()
    }
}

#[no_mangle]
pub extern "C" fn pcai_create_string_buffer(input: *const c_char) -> PcaiStringBuffer {
    if input.is_null() {
        return PcaiStringBuffer::null();
    }
    // SAFETY: `input` was checked non-null; FFI caller guarantees it is a valid NUL-terminated C string.
    let c_str = unsafe { CStr::from_ptr(input) };
    match c_str.to_str() {
        Ok(s) => PcaiStringBuffer::from_string(s),
        Err(_) => PcaiStringBuffer::error(PcaiStatus::InvalidUtf8),
    }
}

#[no_mangle]
pub extern "C" fn pcai_free_string_buffer(buffer: *mut PcaiStringBuffer) {
    if !buffer.is_null() {
        // SAFETY: `buffer` was checked non-null; FFI caller guarantees exclusive access to a valid `PcaiStringBuffer`.
        let buf = unsafe { &mut *buffer };
        if !buf.data.is_null() {
            // SAFETY: `buf.data` was allocated via `CString::into_raw` by this library and is freed once, then nulled.
            unsafe {
                let _ = CString::from_raw(buf.data);
            }
            buf.data = std::ptr::null_mut();
            buf.length = 0;
        }
    }
}

#[no_mangle]
pub extern "C" fn pcai_free_byte_buffer(buffer: *mut PcaiByteBuffer) {
    if !buffer.is_null() {
        // SAFETY: `buffer` was checked non-null; FFI caller guarantees exclusive access to a valid `PcaiByteBuffer`.
        let buf = unsafe { &mut *buffer };
        if !buf.data.is_null() {
            let bytes = std::ptr::slice_from_raw_parts_mut(buf.data, buf.length);
            // SAFETY: a successful buffer owns this boxed slice and its fields
            // retain the original pointer and length until the first release.
            drop(unsafe { Box::from_raw(bytes) });
            buf.data = std::ptr::null_mut();
            buf.length = 0;
        }
    }
}

pub fn rust_str_to_c(s: &str) -> *mut c_char {
    match CString::new(s) {
        Ok(c_string) => c_string.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Convert a C string to a Rust string slice.
///
/// # Safety
///
/// `ptr` must be a valid, null-terminated C string.
pub unsafe fn c_str_to_rust<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` was checked non-null; caller guarantees it is a valid NUL-terminated C string living at least `'a`.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

pub fn json_to_buffer<T: serde::Serialize>(value: &T) -> PcaiStringBuffer {
    match serde_json::to_string(value) {
        Ok(json) => PcaiStringBuffer::from_string(&json),
        Err(_) => PcaiStringBuffer::error(PcaiStatus::JsonError),
    }
}

pub fn json_to_buffer_pretty<T: serde::Serialize>(value: &T) -> PcaiStringBuffer {
    match serde_json::to_string_pretty(value) {
        Ok(json) => PcaiStringBuffer::from_string(&json),
        Err(_) => PcaiStringBuffer::error(PcaiStatus::JsonError),
    }
}

pub fn rust_str_to_buffer(s: &str) -> PcaiStringBuffer {
    PcaiStringBuffer::from_string(s)
}

pub fn bytes_to_buffer(data: Vec<u8>) -> PcaiByteBuffer {
    PcaiByteBuffer::from_vec(data)
}

pub fn error_buffer(status: PcaiStatus) -> PcaiStringBuffer {
    PcaiStringBuffer::error(status)
}
