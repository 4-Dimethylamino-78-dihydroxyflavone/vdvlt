//! The one question that needs the operating system: was vdvlt started by a
//! drop or a double-click (its own console window, which closes the moment it
//! exits) or from a shell someone is sitting in?

#[cfg(windows)]
pub fn owns_console() -> bool {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
    }
    let mut ids = [0u32; 4];
    // One attached process means the console belongs to us alone.
    unsafe { GetConsoleProcessList(ids.as_mut_ptr(), ids.len() as u32) == 1 }
}

#[cfg(not(windows))]
pub fn owns_console() -> bool {
    false
}
