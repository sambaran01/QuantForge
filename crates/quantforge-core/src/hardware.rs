//! Runtime hardware discovery used to qualify machine-specific benchmarks.

/// CPU, memory, and OS capabilities detected on the current host.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HardwareCapabilities {
    pub cpu_vendor: Option<String>,
    pub cpu_model: Option<String>,
    pub physical_cores: Option<u32>,
    pub logical_processors: u32,
    /// Features usable by this process, including the OS-enabled vector state.
    pub instruction_sets: Vec<String>,
    pub avx2: bool,
    pub avx512: Vec<String>,
    pub vnni: Vec<String>,
    pub installed_memory_bytes: Option<u64>,
    pub available_memory_bytes: Option<u64>,
    pub windows_version: Option<String>,
}

/// Detects the active host. Unknown OS data is kept as `None`, never guessed.
pub fn detect() -> HardwareCapabilities {
    let cpu = x86::detect();
    let (installed_memory_bytes, available_memory_bytes, windows_version, physical_cores) =
        windows::detect();
    HardwareCapabilities {
        cpu_vendor: cpu.vendor,
        cpu_model: cpu.model,
        physical_cores,
        logical_processors: std::thread::available_parallelism()
            .ok()
            .and_then(|count| u32::try_from(count.get()).ok())
            .unwrap_or(1),
        instruction_sets: cpu.instruction_sets,
        avx2: cpu.avx2,
        avx512: cpu.avx512,
        vnni: cpu.vnni,
        installed_memory_bytes,
        available_memory_bytes,
        windows_version,
    }
}

#[derive(Default)]
struct CpuCapabilities {
    vendor: Option<String>,
    model: Option<String>,
    instruction_sets: Vec<String>,
    avx2: bool,
    avx512: Vec<String>,
    vnni: Vec<String>,
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use super::CpuCapabilities;
    use std::arch::x86_64::{__cpuid, __cpuid_count};

    pub(super) fn detect() -> CpuCapabilities {
        // CPUID is available on all x86-64 processors.
        let maximum = __cpuid(0);
        let vendor_leaf = maximum;
        let vendor_bytes = [
            vendor_leaf.ebx.to_le_bytes(),
            vendor_leaf.edx.to_le_bytes(),
            vendor_leaf.ecx.to_le_bytes(),
        ]
        .concat();
        let vendor = String::from_utf8(vendor_bytes).ok();

        let extended_maximum = __cpuid(0x8000_0000).eax;
        let mut result = CpuCapabilities {
            vendor,
            ..CpuCapabilities::default()
        };
        if extended_maximum >= 0x8000_0004 {
            let mut brand = Vec::with_capacity(48);
            for leaf in 0x8000_0002..=0x8000_0004 {
                let data = __cpuid(leaf);
                brand.extend_from_slice(&data.eax.to_le_bytes());
                brand.extend_from_slice(&data.ebx.to_le_bytes());
                brand.extend_from_slice(&data.ecx.to_le_bytes());
                brand.extend_from_slice(&data.edx.to_le_bytes());
            }
            let model = String::from_utf8_lossy(&brand)
                .trim_matches('\0')
                .trim()
                .to_owned();
            if !model.is_empty() {
                result.model = Some(model);
            }
        }

        let basic = __cpuid(1);
        let osxsave = basic.ecx & (1 << 27) != 0;
        let avx_cpu = basic.ecx & (1 << 28) != 0;
        let vector_state = if osxsave && avx_cpu {
            // SAFETY: XGETBV is executed only when CPUID reports OSXSAVE and AVX.
            unsafe { xgetbv_zero() }
        } else {
            0
        };
        if basic.edx & (1 << 26) != 0 {
            result.instruction_sets.push("SSE2".into());
        }
        if vector_state & 0x6 == 0x6 {
            let maximum_basic = maximum.eax;
            if maximum_basic >= 7 {
                let features = __cpuid_count(7, 0);
                if features.ebx & (1 << 5) != 0 {
                    result.avx2 = true;
                    result.instruction_sets.push("AVX2".into());
                }
                if vector_state & 0xe6 == 0xe6 && features.ebx & (1 << 16) != 0 {
                    result.avx512.push("AVX512F".into());
                    result.instruction_sets.push("AVX512F".into());
                    for (name, bit) in [("AVX512BW", 30), ("AVX512VL", 31)] {
                        if features.ebx & (1 << bit) != 0 {
                            result.avx512.push(name.into());
                            result.instruction_sets.push(name.into());
                        }
                    }
                    if features.ecx & (1 << 11) != 0 {
                        result.vnni.push("AVX512VNNI".into());
                    }
                }
                if maximum_basic >= 7 && features.eax >= 1 {
                    let features_1 = __cpuid_count(7, 1);
                    if features_1.eax & (1 << 4) != 0 {
                        result.vnni.push("AVX-VNNI".into());
                    }
                }
            }
        }
        result.instruction_sets.sort();
        result.instruction_sets.dedup();
        result.avx512.sort();
        result.vnni.sort();
        result
    }

    #[allow(unsafe_code)]
    unsafe fn xgetbv_zero() -> u64 {
        let low: u32;
        let high: u32;
        // SAFETY: the caller checked OSXSAVE and AVX support before executing XGETBV.
        unsafe {
            std::arch::asm!(
                "xgetbv",
                in("ecx") 0_u32,
                out("eax") low,
                out("edx") high,
                options(nomem, nostack, preserves_flags)
            );
        }
        (u64::from(high) << 32) | u64::from(low)
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod x86 {
    use super::CpuCapabilities;
    pub(super) fn detect() -> CpuCapabilities {
        CpuCapabilities::default()
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod windows {
    use std::mem::size_of;

    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_physical: u64,
        available_physical: u64,
        total_page_file: u64,
        available_page_file: u64,
        total_virtual: u64,
        available_virtual: u64,
        available_extended_virtual: u64,
    }

    #[repr(C)]
    struct OsVersionInfoW {
        size: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform: u32,
        service_pack: [u16; 128],
    }

    type LogicalProcessorRelationship = i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
        fn GetLogicalProcessorInformationEx(
            relationship: LogicalProcessorRelationship,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(version: *mut OsVersionInfoW) -> i32;
    }

    pub(super) fn detect() -> (Option<u64>, Option<u64>, Option<String>, Option<u32>) {
        let (installed, available) = memory();
        let version = version();
        let physical_cores = physical_cores();
        (installed, available, version, physical_cores)
    }

    fn memory() -> (Option<u64>, Option<u64>) {
        let mut status = MemoryStatusEx {
            length: size_of::<MemoryStatusEx>() as u32,
            memory_load: 0,
            total_physical: 0,
            available_physical: 0,
            total_page_file: 0,
            available_page_file: 0,
            total_virtual: 0,
            available_virtual: 0,
            available_extended_virtual: 0,
        };
        // SAFETY: the structure matches MEMORYSTATUSEX and its size is initialized.
        let succeeded = unsafe { GlobalMemoryStatusEx(&mut status) != 0 };
        if succeeded {
            (Some(status.total_physical), Some(status.available_physical))
        } else {
            (None, None)
        }
    }

    fn version() -> Option<String> {
        let mut version = OsVersionInfoW {
            size: size_of::<OsVersionInfoW>() as u32,
            major: 0,
            minor: 0,
            build: 0,
            platform: 0,
            service_pack: [0; 128],
        };
        // SAFETY: the buffer matches OSVERSIONINFOW and its size is initialized.
        if unsafe { RtlGetVersion(&mut version) } != 0 {
            return None;
        }
        Some(format!(
            "Windows {}.{}.{}",
            version.major, version.minor, version.build
        ))
    }

    fn physical_cores() -> Option<u32> {
        const RELATION_PROCESSOR_CORE: LogicalProcessorRelationship = 0;
        let mut required = 0_u32;
        // SAFETY: null buffer and zero length request the required buffer size.
        let first_succeeded = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                std::ptr::null_mut(),
                &mut required,
            ) != 0
        };
        if first_succeeded || required < 8 {
            return None;
        }
        let word_count = usize::try_from(required).ok()?.checked_add(7)? / 8;
        let mut buffer = vec![0_u64; word_count];
        // SAFETY: the aligned allocation is at least the requested byte length.
        let filled = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                buffer.as_mut_ptr().cast::<u8>(),
                &mut required,
            ) != 0
        };
        let length = usize::try_from(required).ok()?;
        if !filled || length > buffer.len().checked_mul(8)? {
            return None;
        }
        let bytes = buffer.as_ptr().cast::<u8>();
        let mut offset = 0_usize;
        let mut count = 0_u32;
        while offset.checked_add(8)? <= length {
            // SAFETY: the bounds check above provides the record header's eight bytes.
            let record_length =
                unsafe { std::ptr::read_unaligned(bytes.add(offset + 4).cast::<u32>()) } as usize;
            if record_length < 8 || offset.checked_add(record_length)? > length {
                return None;
            }
            count = count.checked_add(1)?;
            offset += record_length;
        }
        (offset == length && count > 0).then_some(count)
    }
}

#[cfg(not(windows))]
mod windows {
    pub(super) fn detect() -> (Option<u64>, Option<u64>, Option<String>, Option<u32>) {
        (None, None, None, None)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn detection_returns_consistent_runtime_feature_lists() {
        let detected = super::detect();
        assert!(detected.logical_processors > 0);
        #[cfg(target_arch = "x86_64")]
        {
            assert!(detected.cpu_vendor.as_ref().is_some_and(|vendor| {
                matches!(vendor.as_str(), "GenuineIntel" | "AuthenticAMD")
            }));
            assert!(detected
                .cpu_model
                .as_ref()
                .is_some_and(|model| !model.is_empty()));
        }
        #[cfg(windows)]
        {
            assert!(detected.physical_cores.is_some_and(|cores| cores > 0));
            assert!(detected
                .installed_memory_bytes
                .is_some_and(|bytes| bytes > 0));
            assert!(detected
                .windows_version
                .as_deref()
                .is_some_and(|version| { version.starts_with("Windows ") }));
        }
        assert_eq!(
            detected.avx2,
            detected.instruction_sets.contains(&"AVX2".into())
        );
        assert!(detected
            .avx512
            .iter()
            .all(|feature| detected.instruction_sets.contains(feature)));
        assert!(detected.vnni.iter().all(|feature| {
            feature == "AVX-VNNI" || detected.avx512.iter().any(|item| item == "AVX512F")
        }));
        if let (Some(total), Some(available)) = (
            detected.installed_memory_bytes,
            detected.available_memory_bytes,
        ) {
            assert!(available <= total);
        }
    }
}
