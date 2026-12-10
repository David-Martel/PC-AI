//! Allocation ownership at the native compact-buffer boundary.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use pcai_core_lib::string::{pcai_free_byte_buffer, PcaiByteBuffer};

#[derive(Clone, Copy)]
struct Allocation {
    pointer: *mut u8,
    layout: Layout,
}

thread_local! {
    static TRACKED: Cell<Option<Allocation>> = const { Cell::new(None) };
    static RELEASE: Cell<Option<Layout>> = const { Cell::new(None) };
}

struct LayoutRecorder;

// SAFETY: the recorder delegates to System, restoring the known original layout
// for the one live allocation under test. TLS access neither allocates nor unwinds.
unsafe impl GlobalAlloc for LayoutRecorder {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller supplied the allocator's required nonzero layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let original = TRACKED
            .try_with(|tracked| {
                let allocation = tracked.get().filter(|allocation| allocation.pointer == pointer)?;
                tracked.set(None);
                let _ = RELEASE.try_with(|released| released.set(Some(layout)));
                Some(allocation.layout)
            })
            .ok()
            .flatten();
        // SAFETY: the tracked pointer is a live System allocation with its
        // recorded layout. Other requests pass through under the caller's contract.
        unsafe { System.dealloc(pointer, original.unwrap_or(layout)) };
    }
}

#[global_allocator]
static ALLOCATOR: LayoutRecorder = LayoutRecorder;

fn observed_release(mut input: Vec<u8>, expected_bytes: &[u8]) -> (Layout, Option<Layout>) {
    let allocation = Allocation {
        pointer: input.as_mut_ptr(),
        layout: Layout::array::<u8>(input.capacity()).unwrap(),
    };
    assert!(allocation.layout.size() > 0);
    RELEASE.set(None);
    TRACKED.set(Some(allocation));

    let mut buffer = PcaiByteBuffer::from_vec(input);
    assert!(buffer.is_valid());
    assert_eq!(buffer.length, expected_bytes.len());
    // SAFETY: the successful constructor holds `length` initialized bytes until free.
    let bytes = unsafe { std::slice::from_raw_parts(buffer.data, buffer.length) };
    assert_eq!(bytes, expected_bytes);
    pcai_free_byte_buffer(&raw mut buffer);
    assert!(buffer.data.is_null());
    assert_eq!(buffer.length, 0);

    TRACKED.set(None);
    (allocation.layout, RELEASE.get())
}

/// Protects: a foreign caller can release any valid compact byte buffer.
/// Detects: the destructor uses length as capacity or leaks an empty reserved allocation.
/// Needs: the default core crate on a host with a system allocator.
/// Breadcrumb: Native/pcai_core/pcai_core_lib/src/string.rs
#[test]
fn byte_buffer_releases_the_original_allocation_layout() {
    let fitted: Box<[u8]> = Box::new([1, 2, 3]);
    let control = observed_release(fitted.into_vec(), &[1, 2, 3]);
    let mut spare = Vec::with_capacity(64);
    spare.extend_from_slice(&[1, 2, 3]);
    assert!(spare.capacity() > spare.len());
    let populated = observed_release(spare, &[1, 2, 3]);
    let empty = observed_release(Vec::with_capacity(64), &[]);

    assert_eq!(control.1, Some(control.0), "exact-capacity positive control");
    assert_eq!(
        (populated.1, empty.1),
        (Some(populated.0), Some(empty.0)),
        "original allocations must be released with their own layouts"
    );
}
