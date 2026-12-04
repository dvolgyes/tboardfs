#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| tboardfs_rust::fuzz::projection(data));
