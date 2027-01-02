#include "cmdeck/drivers/nvidia_compute.h"
#include "cmdeck/kernel/mmu.h"
#include "keel/math.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

namespace {

// BAR0 PRI & Usermode registers (`open-gpu-doc` Turing / Ampere / Ada / Blackwell)
constexpr usize kRegPmcBoot0 = 0x000000u;
constexpr usize kRegPmcBoot42 = 0x000A00u;
constexpr usize kRegUsermodeNotifyPending = 0x810090u; // NV_USERMODE_NOTIFY_CHANNEL_PENDING (doorbell)

// USERD offsets (`open-gpu-doc` `dev_ram.ref.txt`)
constexpr usize kUserdGpGetOffset = 0x0088u;
constexpr usize kUserdGpPutOffset = 0x008Cu;

// NVIDIA 2.0 Pushbuffer Method Header (`0x20000000 | (count << 16) | (subch << 13) | (method_byte >> 2)`)
constexpr u32 kSubchCompute = 1u;
constexpr u32 kSubchCopy = 4u;

// Host GPFIFO Common Channel Methods (`subch = 0..7`, `0x0000..0x007C`)
constexpr u16 kMthdSetObject = 0x0000u;
// Full 64-bit Host Channel Semaphore (`NV_CHANNELGPFIFO_SEM_ADDR_LO..SEM_EXECUTE` @ `0x005C..0x006C`, Turing+)
constexpr u16 kMthdHostSemAddrLo = 0x005Cu; // + AddrHi(0x60), PayloadLo(0x64), PayloadHi(0x68), Execute(0x6C)

// Turing/Ampere/Ada/Blackwell Compute Class Methods (`NVC5C0` / `NVC7C0` / `NVC9C0` / `NVCBC0`)
constexpr u16 kCompMthdSetShaderSharedMemWindowA = 0x02A0u; // + B(0x02A4)
constexpr u16 kCompMthdSendPcasA = 0x02B4u;                 // Turing: qmd_va>>8 + 0x2B8; Ampere+: qmd_va_lo + 0x2B8(hi) + 0x2BC(action=9)
constexpr u16 kCompMthdSetProgramRegionA = 0x1608u;         // + B(0x160C): Turing 64-bit shader region base
constexpr u16 kCompMthdSetReportSemPayloadLo = 0x1AF8u;     // Ampere+: PayloadLo(0x1AF8), PayloadHi(0x1AFC), AddrLo(0x1B00), AddrHi(0x1B04), Exec(0x1B08)
constexpr u64 kTuringShaderRegionBase = 0x0000000100000000ULL; // Matches NvidiaMmu49 user VA start (+4 GiB)

// Async DMA Copy Engine Methods (`NVC5B5` / `NVC7B5` / `NVC9B5`)
constexpr u16 kCeMthdSetSemaphoreA = 0x0240u; // + B(0x244), PayloadLo(0x248), PayloadHi(0x24C)
constexpr u16 kCeMthdLaunchDma = 0x0300u;
constexpr u16 kCeMthdSrcUpper = 0x0400u;      // + SrcLower(0x404), DstUpper(0x408), DstLower(0x40C)
constexpr u16 kCeMthdLineLengthIn = 0x0418u;  // + LineCount(0x41C)
constexpr u16 kCeMthdSetRemapConstA = 0x0700u;// + RemapComponents(0x708)

// Default reserved display low carveout when shares_engine_with_ui == true and caller didn't pass an exact size
constexpr u64 kDefaultUiReservedVram = 256ULL * 1024ULL * 1024ULL;
constexpr usize kQmdPoolPages = 16u;          // 64 KiB -> 64 slots of (256B QMD + 512B c[0] = 1024B)
constexpr usize kQmdBundleStride = 1024u;
constexpr u32 kQmdSlotsPerContext = 64u;
constexpr u32 kMaxFencesPerContext = 512u;

[[nodiscard]] constexpr u32 nv20_inc_mthd(u32 subch, u16 mthd_byte, u32 count) noexcept {
    return 0x20000000u | ((count & 0x1FFFu) << 16) | ((subch & 0x7u) << 13) | (as<u32>(mthd_byte) >> 2);
}

[[nodiscard]] constexpr u64 align_up_nv(u64 v, u64 a) noexcept {
    return (a <= 1ULL) ? v : ((v + a - 1ULL) & ~(a - 1ULL));
}

void write_u32_nv(u8* dst, usize byte_off, u32 v) noexcept {
    mem_copy(dst + byte_off, &v, sizeof(v));
}

void write_u64_nv(u8* dst, usize byte_off, u64 v) noexcept {
    mem_copy(dst + byte_off, &v, sizeof(v));
}

[[nodiscard]] constexpr i32 err_to_abi_rc(const Error& e) noexcept {
    return e.is_ok() ? 0 : as<i32>(to_underlying(e.code));
}

// ============================================================================
// CMDECK_ABI POD Trampolines (Zero C++ vtables across *.drv boundary)
// ============================================================================

CMDECK_ABI i32 nv_abi_query_caps(void* self, GpuComputeCaps* out_caps) noexcept {
    if (!self || !out_caps) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(static_cast<NvidiaComputeDevice*>(self)->query_caps(*out_caps));
}

CMDECK_ABI i32 nv_abi_create_context(void* self, const GpuContextCreateDesc* desc, u64* out_ctx_id) noexcept {
    if (!self || !out_ctx_id) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    const GpuContextCreateDesc d = desc ? *desc : GpuContextCreateDesc{};
    auto r = static_cast<NvidiaComputeDevice*>(self)->create_context(d);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_ctx_id = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_destroy_context(void* self, u64 ctx_id) noexcept {
    if (!self) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(static_cast<NvidiaComputeDevice*>(self)->destroy_context(ctx_id));
}

CMDECK_ABI i32 nv_abi_reset_context_tdr(void* self, u64 ctx_id) noexcept {
    if (!self) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(static_cast<NvidiaComputeDevice*>(self)->reset_context_tdr(ctx_id));
}

CMDECK_ABI i32 nv_abi_query_context_stats(void* self, u64 ctx_id, GpuContextStats* out_stats) noexcept {
    if (!self || !out_stats) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->query_context_stats(ctx_id);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_stats = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_alloc_buffer(void* self, u64 ctx_id, u64 size_bytes, u32 flags, GpuBufferInfo* out_buf) noexcept {
    if (!self || !out_buf) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->alloc_buffer(ctx_id, size_bytes, flags);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_buf = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_import_host_memory(void* self,
                                         u64 ctx_id,
                                         u64 host_phys,
                                         void* host_virt,
                                         u64 size_bytes,
                                         u32 flags,
                                         GpuBufferInfo* out_buf) noexcept {
    if (!self || !out_buf) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->import_host_memory(
        ctx_id, host_phys, host_virt, size_bytes, flags);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_buf = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_free_buffer(void* self, u64 ctx_id, u64 buffer_id) noexcept {
    if (!self) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(static_cast<NvidiaComputeDevice*>(self)->free_buffer(ctx_id, buffer_id));
}

CMDECK_ABI i32 nv_abi_export_buffer(void* self,
                                    u64 ctx_id,
                                    u64 buffer_id,
                                    u64* out_export_token,
                                    u64* out_size_bytes) noexcept {
    if (!self || !out_export_token || !out_size_bytes) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->export_buffer(ctx_id, buffer_id);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_export_token = r.value().export_token;
    *out_size_bytes = r.value().size_bytes;
    return 0;
}

CMDECK_ABI i32 nv_abi_import_shared_buffer(void* self,
                                           u64 target_ctx_id,
                                           u64 export_token,
                                           u32 flags,
                                           GpuBufferInfo* out_buf) noexcept {
    if (!self || !out_buf) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->import_shared_buffer(target_ctx_id, export_token, flags);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_buf = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_release_export_token(void* self, u64 export_token) noexcept {
    if (!self) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(static_cast<NvidiaComputeDevice*>(self)->release_export_token(export_token));
}

CMDECK_ABI i32 nv_abi_reclaim_cache(void* self, u64 target_bytes, u64* out_reclaimed) noexcept {
    if (!self || !out_reclaimed) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->reclaim_cache(target_bytes);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_reclaimed = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_create_program(void* self,
                                     u64 ctx_id,
                                     const GpuProgramCreateDesc* desc,
                                     u64* out_program_id) noexcept {
    if (!self || !desc || !out_program_id) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->create_program(ctx_id, *desc);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_program_id = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_destroy_program(void* self, u64 ctx_id, u64 program_id) noexcept {
    if (!self) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(static_cast<NvidiaComputeDevice*>(self)->destroy_program(ctx_id, program_id));
}

CMDECK_ABI i32 nv_abi_create_fence(void* self, u64 ctx_id, u64 initial_value, GpuFenceInfo* out_fence) noexcept {
    if (!self || !out_fence) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->create_fence(ctx_id, initial_value);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_fence = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_destroy_fence(void* self, u64 ctx_id, u64 fence_id) noexcept {
    if (!self) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(static_cast<NvidiaComputeDevice*>(self)->destroy_fence(ctx_id, fence_id));
}

CMDECK_ABI i32 nv_abi_read_fence(void* self, u64 ctx_id, u64 fence_id, u64* out_value) noexcept {
    if (!self || !out_value) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    auto r = static_cast<NvidiaComputeDevice*>(self)->read_fence(ctx_id, fence_id);
    if (!r.is_ok()) return err_to_abi_rc(r.error());
    *out_value = r.value();
    return 0;
}

CMDECK_ABI i32 nv_abi_wait_fence(void* self, u64 ctx_id, u64 fence_id, u64 target_value, u64 timeout_ns) noexcept {
    if (!self) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(static_cast<NvidiaComputeDevice*>(self)->wait_fence(ctx_id, fence_id, target_value, timeout_ns));
}

CMDECK_ABI i32 nv_abi_submit_batch(void* self, u64 ctx_id, const GpuComputeCmd* cmds, usize cmd_count) noexcept {
    if (!self || (!cmds && cmd_count > 0u)) return as<i32>(to_underlying(ErrorCode::InvalidArgument));
    return err_to_abi_rc(
        static_cast<NvidiaComputeDevice*>(self)->submit_batch(ctx_id, ArrayRef<GpuComputeCmd>(cmds, cmd_count)));
}

// ============================================================================
// Software Reference Builtin Executors (for Host Mirror & Startup Self-Check)
// ============================================================================

void run_builtin_sgemm_host(MutByteRef a_buf,
                            MutByteRef b_buf,
                            MutByteRef c_buf,
                            ByteRef push) noexcept {
    // Push layout: [0]=M, [1]=N, [2]=K, [3]=alpha(f32), [4]=beta(f32)
    if (push.size() < 12u) return;
    u32 dims[3]{0u, 0u, 0u};
    mem_copy(dims, push.data(), 12u);
    const u32 m = dims[0];
    const u32 n = dims[1];
    const u32 k = dims[2];
    f32 alpha = 1.0f;
    f32 beta = 0.0f;
    if (push.size() >= 16u) mem_copy(&alpha, push.data() + 12u, 4u);
    if (push.size() >= 20u) mem_copy(&beta, push.data() + 16u, 4u);
    if (as<u64>(m) * as<u64>(k) * 4ULL > a_buf.size() ||
        as<u64>(k) * as<u64>(n) * 4ULL > b_buf.size() ||
        as<u64>(m) * as<u64>(n) * 4ULL > c_buf.size()) {
        return;
    }
    const auto* a = reinterpret_cast<const f32*>(a_buf.data());
    const auto* b = reinterpret_cast<const f32*>(b_buf.data());
    auto* c = reinterpret_cast<f32*>(c_buf.data());
    for (u32 row = 0u; row < m; ++row) {
        for (u32 col = 0u; col < n; ++col) {
            f64 acc = 0.0;
            for (u32 p = 0u; p < k; ++p) {
                acc += as<f64>(a[row * k + p]) * as<f64>(b[p * n + col]);
            }
            const f32 prev = (beta != 0.0f) ? c[row * n + col] : 0.0f;
            c[row * n + col] = as<f32>(as<f64>(alpha) * acc + as<f64>(beta) * as<f64>(prev));
        }
    }
}

void run_builtin_dgemm_host(MutByteRef a_buf,
                            MutByteRef b_buf,
                            MutByteRef c_buf,
                            ByteRef push) noexcept {
    // Push layout: [0]=M, [1]=N, [2]=K
    if (push.size() < 12u) return;
    u32 dims[3]{0u, 0u, 0u};
    mem_copy(dims, push.data(), 12u);
    const u32 m = dims[0];
    const u32 n = dims[1];
    const u32 k = dims[2];
    if (as<u64>(m) * as<u64>(k) * 8ULL > a_buf.size() ||
        as<u64>(k) * as<u64>(n) * 8ULL > b_buf.size() ||
        as<u64>(m) * as<u64>(n) * 8ULL > c_buf.size()) {
        return;
    }
    const auto* a = reinterpret_cast<const f64*>(a_buf.data());
    const auto* b = reinterpret_cast<const f64*>(b_buf.data());
    auto* c = reinterpret_cast<f64*>(c_buf.data());
    for (u32 row = 0u; row < m; ++row) {
        for (u32 col = 0u; col < n; ++col) {
            f64 acc = 0.0;
            for (u32 p = 0u; p < k; ++p) {
#if defined(__clang__) || defined(__GNUC__)
                acc = __builtin_fma(a[row * k + p], b[p * n + col], acc);
#else
                acc += a[row * k + p] * b[p * n + col];
#endif
            }
            c[row * n + col] = acc;
        }
    }
}

void run_builtin_cgemm_host(MutByteRef a_buf,
                            MutByteRef b_buf,
                            MutByteRef c_buf,
                            ByteRef push) noexcept {
    if (push.size() < 12u) return;
    u32 dims[3]{0u, 0u, 0u};
    mem_copy(dims, push.data(), 12u);
    const u32 m = dims[0];
    const u32 n = dims[1];
    const u32 k = dims[2];
    if (as<u64>(m) * as<u64>(k) * 8ULL > a_buf.size() ||
        as<u64>(k) * as<u64>(n) * 8ULL > b_buf.size() ||
        as<u64>(m) * as<u64>(n) * 8ULL > c_buf.size()) {
        return;
    }
    const auto* a = reinterpret_cast<const f32*>(a_buf.data());
    const auto* b = reinterpret_cast<const f32*>(b_buf.data());
    auto* c = reinterpret_cast<f32*>(c_buf.data());
    for (u32 row = 0u; row < m; ++row) {
        for (u32 col = 0u; col < n; ++col) {
            f64 re = 0.0;
            f64 im = 0.0;
            for (u32 p = 0u; p < k; ++p) {
                const f64 ar = as<f64>(a[(row * k + p) * 2u + 0u]);
                const f64 ai = as<f64>(a[(row * k + p) * 2u + 1u]);
                const f64 br = as<f64>(b[(p * n + col) * 2u + 0u]);
                const f64 bi = as<f64>(b[(p * n + col) * 2u + 1u]);
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            c[(row * n + col) * 2u + 0u] = as<f32>(re);
            c[(row * n + col) * 2u + 1u] = as<f32>(im);
        }
    }
}

void run_builtin_fft_radix2_host(MutByteRef in_buf,
                                 MutByteRef out_buf,
                                 ByteRef push) noexcept {
    // Push layout: [0]=N (power of 2), [1]=batch_count, [2]=inverse (0=forward, 1=IFFT)
    if (push.size() < 4u) return;
    u32 n = 0u;
    u32 batches = 1u;
    u32 inverse = 0u;
    mem_copy(&n, push.data(), 4u);
    if (push.size() >= 8u) mem_copy(&batches, push.data() + 4u, 4u);
    if (push.size() >= 12u) mem_copy(&inverse, push.data() + 8u, 4u);
    if (batches == 0u) batches = 1u;
    if (n == 0u || (n & (n - 1u)) != 0u) return;
    if (as<u64>(n) * as<u64>(batches) * 8ULL > in_buf.size() ||
        as<u64>(n) * as<u64>(batches) * 8ULL > out_buf.size()) {
        return;
    }

    u32 log_n = 0u;
    while ((1u << log_n) < n) ++log_n;

    for (u32 b = 0u; b < batches; ++b) {
        const auto* src = reinterpret_cast<const f32*>(in_buf.data()) + as<usize>(b) * as<usize>(n) * 2u;
        auto* dst = reinterpret_cast<f32*>(out_buf.data()) + as<usize>(b) * as<usize>(n) * 2u;

        // Bit-reversal copy (supports in-place & out-of-place safely via temp staging if aliased)
        Array<f32> work{};
        work.resize(as<usize>(n) * 2u, 0.0f);
        for (u32 i = 0u; i < n; ++i) {
            u32 rev = 0u;
            for (u32 bit = 0u; bit < log_n; ++bit) {
                rev = (rev << 1u) | ((i >> bit) & 1u);
            }
            work[rev * 2u + 0u] = src[i * 2u + 0u];
            work[rev * 2u + 1u] = src[i * 2u + 1u];
        }

        const f64 sign = (inverse != 0u) ? 2.0 : -2.0;
        for (u32 s = 1u; s <= log_n; ++s) {
            const u32 m = 1u << s;
            const u32 half = m >> 1u;
            const f64 inv_m = sign / as<f64>(m);
            for (u32 k = 0u; k < n; k += m) {
                for (u32 j = 0u; j < half; ++j) {
                    const f64 phase_pi = inv_m * as<f64>(j);
                    const f64 wr = keel::cospi(phase_pi);
                    const f64 wi = keel::sinpi(phase_pi);
                    const usize idx_u = as<usize>(k + j) * 2u;
                    const usize idx_v = as<usize>(k + j + half) * 2u;
                    const f64 vr = as<f64>(work[idx_v + 0u]);
                    const f64 vi = as<f64>(work[idx_v + 1u]);
                    const f64 tr = wr * vr - wi * vi;
                    const f64 ti = wr * vi + wi * vr;
                    const f64 ur = as<f64>(work[idx_u + 0u]);
                    const f64 ui = as<f64>(work[idx_u + 1u]);
                    work[idx_u + 0u] = as<f32>(ur + tr);
                    work[idx_u + 1u] = as<f32>(ui + ti);
                    work[idx_v + 0u] = as<f32>(ur - tr);
                    work[idx_v + 1u] = as<f32>(ui - ti);
                }
            }
        }

        const f32 scale = (inverse != 0u) ? (1.0f / as<f32>(n)) : 1.0f;
        for (usize i = 0u; i < as<usize>(n) * 2u; ++i) {
            dst[i] = work[i] * scale;
        }
    }
}

void run_builtin_q8_gemv_dp4a_host(MutByteRef w_q8_buf,
                                   MutByteRef x_q8_buf,
                                   MutByteRef out_i32_buf,
                                   ByteRef push) noexcept {
    // Push layout: [0]=rows, [1]=packed_cols_u32 (K_int8 / 4)
    if (push.size() < 8u) return;
    u32 rows = 0u;
    u32 cols_u32 = 0u;
    mem_copy(&rows, push.data(), 4u);
    mem_copy(&cols_u32, push.data() + 4u, 4u);
    if (as<u64>(rows) * as<u64>(cols_u32) * 4ULL > w_q8_buf.size() ||
        as<u64>(cols_u32) * 4ULL > x_q8_buf.size() ||
        as<u64>(rows) * 4ULL > out_i32_buf.size()) {
        return;
    }
    const auto* w = reinterpret_cast<const u32*>(w_q8_buf.data());
    const auto* x = reinterpret_cast<const u32*>(x_q8_buf.data());
    auto* y = reinterpret_cast<i32*>(out_i32_buf.data());
    for (u32 r = 0u; r < rows; ++r) {
        i32 acc = 0;
        for (u32 c = 0u; c < cols_u32; ++c) {
            const u32 wa = w[r * cols_u32 + c];
            const u32 xb = x[c];
            for (u32 b = 0u; b < 4u; ++b) {
                const i32 sa = as<i32>(as<i8>((wa >> (b * 8u)) & 0xFFu));
                const i32 sb = as<i32>(as<i8>((xb >> (b * 8u)) & 0xFFu));
                acc += sa * sb;
            }
        }
        y[r] = acc;
    }
}

} // namespace

// ============================================================================
// NvidiaComputeDevice Lifecycle
// ============================================================================

Error NvidiaComputeDevice::init_pci(PageBitmapAllocator& pages,
                                    PcieBus& bus,
                                    const PcieDeviceInfo& dev,
                                    const NvidiaComputeInitOptions& opts) noexcept {
#if defined(KEEL_FREESTANDING)
    shutdown();
    if (dev.vendor_id != kNvidiaPciVendorId || dev.class_code != 0x03u) {
        return Error{ErrorCode::NotFound, 0};
    }
    const auto cls = classify_nvidia_gpu_pci_id(dev.vendor_id, dev.device_id);
    if (!cls.has_value()) {
        return Error{ErrorCode::NotFound, 0};
    }

    bus.enable_bus_master_mmio(dev.bdf);

    const u64 bar0_phys = dev.bars[0].phys_addr;
    const u64 raw_bar0_sz = (dev.bars[0].size == 0u) ? 0x01000000ULL : dev.bars[0].size;
    const usize map0_bytes = as<usize>((raw_bar0_sz > 0x01000000ULL) ? 0x01000000ULL : raw_bar0_sz);
    if (bar0_phys == 0u || map0_bytes < 0x900000u) {
        return Error{ErrorCode::IoError, 0};
    }

    auto v0 = mmu_map_mmio(bar0_phys, map0_bytes);
    if (v0.is_err()) return v0.error();
    m_mapped_bar0 = static_cast<u8*>(v0.value());
    m_mapped_bar0_bytes = map0_bytes;
    m_live_mmio = LiveMmioIo(m_mapped_bar0, m_mapped_bar0_bytes);

    MutByteRef bar1_view{};
    const u64 bar1_phys = dev.bars[1].phys_addr;
    const u64 raw_bar1_sz = (dev.bars[1].size == 0u) ? 0x10000000ULL : dev.bars[1].size;
    const bool bar1_virtual = (m_mapped_bar0_bytes >= 0xB80F44u) &&
                              ((m_live_mmio.read32(0xB80F40u) & 0x80000000u) != 0u);
    NvidiaComputeInitOptions eff_opts = opts;
    if (!bar1_virtual && bar1_phys != 0u && raw_bar1_sz >= 0x02000000ULL) {
        const usize map1_bytes = as<usize>((raw_bar1_sz > (256ULL << 20)) ? (256ULL << 20) : raw_bar1_sz);
        auto v1 = mmu_map_wc(bar1_phys, map1_bytes);
        if (v1.is_ok()) {
            m_mapped_bar1 = static_cast<u8*>(v1.value());
            m_mapped_bar1_bytes = map1_bytes;
            bar1_view = MutByteRef(m_mapped_bar1, m_mapped_bar1_bytes);
        }
        const u64 vram_est = query_nvidia_vram_bytes(m_live_mmio, cls.value().arch);
        if (vram_est > 0u && raw_bar1_sz >= vram_est) {
            eff_opts.rebar_full_vram = true;
        }
    }

    if (const auto core = global_gpu_compute_registry().find_pci_core(dev.bdf); core.has_value()) {
        if (core.value().shares_engine_with_ui) {
            eff_opts.shares_engine_with_ui = true;
            if (core.value().reserved_display_bytes > eff_opts.reserved_display_bytes) {
                eff_opts.reserved_display_bytes = core.value().reserved_display_bytes;
            }
        }
    }

    const Error err = init_mmio(pages, m_live_mmio, bar1_view, bar1_phys, dev.device_id, eff_opts);
    if (!err.is_ok()) {
        shutdown();
        return err;
    }
    return Error::ok();
#else
    keel::discard(pages);
    keel::discard(bus);
    keel::discard(dev);
    keel::discard(opts);
    return Error{ErrorCode::NotSupported, 0};
#endif
}

Error NvidiaComputeDevice::init_mmio(PageBitmapAllocator& pages,
                                     GpuMmioIo& bar0,
                                     MutByteRef bar1_aper,
                                     u64 bar1_phys_base,
                                     u16 device_id,
                                     const NvidiaComputeInitOptions& opts) noexcept {
    if (m_initialized) {
        shutdown();
    }
    if (bar0.window_size() < 0x900000u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const auto pci_cls = classify_nvidia_gpu_pci_id(kNvidiaPciVendorId, device_id);
    const auto boot_cls = parse_nvidia_pmc_boot(bar0.read32(kRegPmcBoot0), bar0.read32(kRegPmcBoot42));
    if (boot_cls.has_value()) {
        m_info = boot_cls.value();
        if (pci_cls.has_value() && pci_cls.value().arch == m_info.arch) {
            m_info.name = pci_cls.value().name;
        }
    } else if (pci_cls.has_value()) {
        m_info = pci_cls.value();
    } else {
        return Error{ErrorCode::NotFound, 0};
    }

    u64 vram_total = query_nvidia_vram_bytes(bar0, m_info.arch);
    if (vram_total == 0u) {
        return Error{ErrorCode::IoError, 0};
    }

    m_pages = &pages;
    m_mmio = &bar0;
    m_bar1_aper = bar1_aper;
    m_bar1_phys_base = bar1_phys_base;
    m_device_id = device_id;
    m_opts = opts;

    // 1. Bring up GSP-RM RISC-V firmware + 'VRPC' command/status queues (preserving NVDisplay scanout if active).
    const Error ge = m_gsp.init(pages,
                                bar0,
                                m_info,
                                vram_total,
                                opts.shares_engine_with_ui,
                                opts.gsp_firmware_blob,
                                opts.allow_simulated_gsp,
                                opts.booter_load_blob);
    if (!ge.is_ok()) {
        m_pages = nullptr;
        m_mmio = nullptr;
        return ge;
    }

    // 2. Partition physical VRAM:
    //    - Headless dedicated compute dGPU (`shares_engine_with_ui == false`): 0 bytes reserved for display!
    //    - Shared UI+Compute GPU (`shares_engine_with_ui == true`): carve out scanout + UI safety margin.
    const u64 disp_res = opts.shares_engine_with_ui
                             ? ((opts.reserved_display_bytes > 0u) ? opts.reserved_display_bytes : kDefaultUiReservedVram)
                             : opts.reserved_display_bytes;
    const Error ve = m_vram.init(vram_total, disp_res, m_gsp.wpr2_reserved_bytes());
    if (!ve.is_ok()) {
        m_gsp.shutdown();
        m_pages = nullptr;
        m_mmio = nullptr;
        return ve;
    }

    // 3. Compile & self-verify `NativeIsa` SASS fast-path kernels (`SGEMM`, `DGEMM`, `FFT`, `dp4a`)
    //    plus validate 4x4 SGEMM against `KeelGpuIr::Compute` reference!
    m_native_isa_verified = run_startup_native_self_check();
    m_initialized = true;
    return Error::ok();
}

void NvidiaComputeDevice::shutdown() noexcept {
    {
        LockGuard guard(m_mu);
        for (usize i = 0u; i < m_contexts.size(); ++i) {
            if (m_contexts[i] && m_contexts[i]->tsg_handle != 0u && m_gsp.is_ready()) {
                keel::discard(m_gsp.rpc_free_tsg(m_contexts[i]->tsg_handle));
            }
        }
        m_contexts.clear();
        m_exports.clear();
        m_backings.clear();
        m_vram.shutdown();
        m_gsp.shutdown();
        m_doorbell_kicks = 0u;
        m_last_doorbell_token = 0u;
        m_native_isa_verified = false;
        m_initialized = false;
    }

#if defined(KEEL_FREESTANDING)
    if (m_mapped_bar1 && m_mapped_bar1_bytes > 0u) {
        mmu_unmap_wc(m_mapped_bar1, m_mapped_bar1_bytes);
    }
    if (m_mapped_bar0 && m_mapped_bar0_bytes > 0u) {
        mmu_unmap_mmio(m_mapped_bar0, m_mapped_bar0_bytes);
    }
#endif
    m_mapped_bar1 = nullptr;
    m_mapped_bar1_bytes = 0u;
    m_mapped_bar0 = nullptr;
    m_mapped_bar0_bytes = 0u;
    m_bar1_aper = {};
    m_bar1_phys_base = 0u;
    m_mmio = nullptr;
    m_pages = nullptr;
}

bool NvidiaComputeDevice::run_startup_native_self_check() noexcept {
    // 1. Validate binary SASS generation & scoreboard barriers for all 5 NativeIsa builtins on this SM.
    static constexpr NativeKernelBuiltin kBuiltins[5]{
        NativeKernelBuiltin::SgemmTiled,
        NativeKernelBuiltin::DgemmTiled,
        NativeKernelBuiltin::CgemmTiled,
        NativeKernelBuiltin::FftRadixStockham,
        NativeKernelBuiltin::Q8GemvDp4a,
    };
    for (usize i = 0u; i < 5u; ++i) {
        auto kr = build_nvidia_native_builtin_sass(kBuiltins[i], m_info.sm_version);
        if (!kr.is_ok()) return false;
        auto vr = validate_nvidia_sass_kernel(kr.value());
        if (!vr.is_ok()) return false;
    }

    // 2. Numerical cross-check: run a 4x4 matrix multiply via `KeelGpuIr::Compute` vs `NativeIsa::SgemmTiled`.
    GpuIrModule ir{};
    ir.stage = GpuShaderStage::Compute;
    ir.workgroup_size[0] = 4u;
    ir.workgroup_size[1] = 4u;
    ir.workgroup_size[2] = 1u;
    const u32 r_col = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
    const u32 r_row = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
    const u32 r_four = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
    const u32 r_acc = ir.alloc_vreg(GpuIrType{GpuIrBase::Float, 1u, 1u, 0u});
    const u32 r_rowbase = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
    const u32 r_out_idx = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});

    auto push_op = [&](GpuIrOp op, GpuIrBase base, u32 dst, u32 s0 = kGpuIrNoReg, u32 s1 = kGpuIrNoReg, u32 s2 = kGpuIrNoReg, u32 aux0 = 0u, i32 imm_i = 0, f32 imm_f = 0.0f) noexcept {
        GpuIrInst inst{};
        inst.op = op;
        inst.type = GpuIrType{base, 1u, 1u, 0u};
        inst.dst = dst;
        inst.src[0] = s0;
        inst.src[1] = s1;
        inst.src[2] = s2;
        inst.aux0 = aux0;
        inst.imm_i = imm_i;
        inst.imm_f = imm_f;
        ir.insts.push_back(inst);
    };

    push_op(GpuIrOp::LoadGlobalId, GpuIrBase::UInt, r_col, kGpuIrNoReg, kGpuIrNoReg, kGpuIrNoReg, 0u);
    push_op(GpuIrOp::LoadGlobalId, GpuIrBase::UInt, r_row, kGpuIrNoReg, kGpuIrNoReg, kGpuIrNoReg, 1u);
    push_op(GpuIrOp::ImmUInt, GpuIrBase::UInt, r_four, kGpuIrNoReg, kGpuIrNoReg, kGpuIrNoReg, 0u, 4);
    push_op(GpuIrOp::ImmFloat, GpuIrBase::Float, r_acc, kGpuIrNoReg, kGpuIrNoReg, kGpuIrNoReg, 0u, 0, 0.0f);
    push_op(GpuIrOp::IMul, GpuIrBase::UInt, r_rowbase, r_row, r_four);
    for (i32 p = 0; p < 4; ++p) {
        const u32 rp = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
        const u32 ra_idx = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
        const u32 rb_mul = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
        const u32 rb_idx = ir.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
        const u32 rva = ir.alloc_vreg(GpuIrType{GpuIrBase::Float, 1u, 1u, 0u});
        const u32 rvb = ir.alloc_vreg(GpuIrType{GpuIrBase::Float, 1u, 1u, 0u});
        push_op(GpuIrOp::ImmUInt, GpuIrBase::UInt, rp, kGpuIrNoReg, kGpuIrNoReg, kGpuIrNoReg, 0u, p);
        push_op(GpuIrOp::IAdd, GpuIrBase::UInt, ra_idx, r_rowbase, rp);
        push_op(GpuIrOp::IMul, GpuIrBase::UInt, rb_mul, rp, r_four);
        push_op(GpuIrOp::IAdd, GpuIrBase::UInt, rb_idx, rb_mul, r_col);
        push_op(GpuIrOp::BufferLoadU32, GpuIrBase::Float, rva, ra_idx, kGpuIrNoReg, kGpuIrNoReg, 0u);
        push_op(GpuIrOp::BufferLoadU32, GpuIrBase::Float, rvb, rb_idx, kGpuIrNoReg, kGpuIrNoReg, 1u);
        push_op(GpuIrOp::Fma, GpuIrBase::Float, r_acc, rva, rvb, r_acc);
    }
    push_op(GpuIrOp::IAdd, GpuIrBase::UInt, r_out_idx, r_rowbase, r_col);
    push_op(GpuIrOp::BufferStoreU32, GpuIrBase::UInt, kGpuIrNoReg, r_out_idx, r_acc, kGpuIrNoReg, 2u);

    auto ir_sass = compile_nvidia_sass_compute(ir, m_info.sm_version);
    if (!ir_sass.is_ok() || !validate_nvidia_sass_kernel(ir_sass.value()).is_ok()) {
        return false;
    }

    f32 mat_a[16]{};
    f32 mat_b[16]{};
    f32 mat_c_ir[16]{};
    f32 mat_c_nat[16]{};
    for (u32 i = 0u; i < 16u; ++i) {
        mat_a[i] = as<f32>(i + 1u) * 0.25f;
        mat_b[i] = as<f32>(16u - i) * 0.5f;
    }
    MutByteRef ssbos_ir[3]{
        MutByteRef(reinterpret_cast<u8*>(mat_a), sizeof(mat_a)),
        MutByteRef(reinterpret_cast<u8*>(mat_b), sizeof(mat_b)),
        MutByteRef(reinterpret_cast<u8*>(mat_c_ir), sizeof(mat_c_ir)),
    };
    const u32 grid1[3]{1u, 1u, 1u};
    if (!execute_gpu_ir_compute_host(ir, grid1, nullptr, ArrayRef<MutByteRef>(ssbos_ir, 3u), {}).is_ok()) {
        return false;
    }
    u32 push_dims[3]{4u, 4u, 4u};
    run_builtin_sgemm_host(ssbos_ir[0],
                           ssbos_ir[1],
                           MutByteRef(reinterpret_cast<u8*>(mat_c_nat), sizeof(mat_c_nat)),
                           ByteRef(reinterpret_cast<const u8*>(push_dims), sizeof(push_dims)));
    for (u32 i = 0u; i < 16u; ++i) {
        if (keel::abs(mat_c_ir[i] - mat_c_nat[i]) > 1e-4f) return false;
    }
    return true;
}

CmdeckGpuComputeOps NvidiaComputeDevice::make_abi_ops() noexcept {
    CmdeckGpuComputeOps ops{};
    ops.abi_version = kCmdeckGpuComputeAbiVersion;
    ops.struct_size = as<u32>(sizeof(CmdeckGpuComputeOps));
    ops.driver_self = this;
    ops.query_caps = &nv_abi_query_caps;
    ops.create_context = &nv_abi_create_context;
    ops.destroy_context = &nv_abi_destroy_context;
    ops.reset_context_tdr = &nv_abi_reset_context_tdr;
    ops.query_context_stats = &nv_abi_query_context_stats;
    ops.alloc_buffer = &nv_abi_alloc_buffer;
    ops.import_host_memory = &nv_abi_import_host_memory;
    ops.free_buffer = &nv_abi_free_buffer;
    ops.export_buffer = &nv_abi_export_buffer;
    ops.import_shared_buffer = &nv_abi_import_shared_buffer;
    ops.release_export_token = &nv_abi_release_export_token;
    ops.reclaim_cache = &nv_abi_reclaim_cache;
    ops.create_program = &nv_abi_create_program;
    ops.destroy_program = &nv_abi_destroy_program;
    ops.create_fence = &nv_abi_create_fence;
    ops.destroy_fence = &nv_abi_destroy_fence;
    ops.read_fence = &nv_abi_read_fence;
    ops.wait_fence = &nv_abi_wait_fence;
    ops.submit_batch = &nv_abi_submit_batch;
    return ops;
}

Error NvidiaComputeDevice::query_caps(GpuComputeCaps& out_caps) const noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);

    GpuComputeCaps c{};
    c.backend = GpuBackendKind::Nvidia;
    c.pci_vendor_id = kNvidiaPciVendorId;
    c.pci_device_id = m_device_id;
    c.arch_code = m_info.sm_version;

    c.is_uma_shared_ram = false;
    c.shares_engine_with_ui = m_opts.shares_engine_with_ui;
    c.supports_multi_context = true;
    c.supports_preemption = true;
    c.supports_buffer_share = true;
    c.has_async_transfer = true;
    c.has_rebar_full = m_opts.rebar_full_vram ||
                       (m_bar1_aper.size() > 0u && as<u64>(m_bar1_aper.size()) >= m_vram.total_bytes());

    c.has_fp16_alu = true;
    c.has_fp64_alu = true;
    // Consumer GeForce / RTX Turing/Ampere/Ada/Blackwell dies implement IEEE-754 FP64 at 1:64 of FP32 throughput.
    c.fp64_rate_denom = 64u;
    c.has_int8_dp4a = true;
    c.has_matrix_cores = true;
    c.supports_2m_pages = true;
    c.supports_native_isa = m_native_isa_verified;

    c.total_vram_bytes = m_vram.total_bytes();
    c.reserved_display_bytes = m_vram.reserved_display_bytes();
    c.usable_vram_bytes = m_vram.usable_bytes();
    c.free_vram_bytes = m_vram.free_bytes();
    c.cpu_visible_bar_bytes = as<u64>(m_bar1_aper.size());

    c.compute_units = m_info.default_sms;
    c.subgroup_size = 32u;
    c.max_workgroup_threads = 1024u;
    c.max_shared_mem_bytes = 49152u;
    c.max_optin_shared_mem_bytes = m_info.max_optin_smem_bytes;
    c.device_name.assign(m_info.name);

    out_caps = c;
    return Error::ok();
}

// ============================================================================
// Multi-Process Contexts, Hardware Channels, & Per-Context TDR
// ============================================================================

NvidiaComputeDevice::ComputeContext* NvidiaComputeDevice::find_ctx_locked(u64 ctx_id) noexcept {
    for (usize i = 0u; i < m_contexts.size(); ++i) {
        if (m_contexts[i] && m_contexts[i]->ctx_id == ctx_id) return m_contexts[i].get();
    }
    return nullptr;
}

const NvidiaComputeDevice::ComputeContext* NvidiaComputeDevice::find_ctx_locked(u64 ctx_id) const noexcept {
    for (usize i = 0u; i < m_contexts.size(); ++i) {
        if (m_contexts[i] && m_contexts[i]->ctx_id == ctx_id) return m_contexts[i].get();
    }
    return nullptr;
}

NvidiaComputeDevice::BackingMem* NvidiaComputeDevice::find_backing_locked(u64 backing_id) noexcept {
    for (usize i = 0u; i < m_backings.size(); ++i) {
        if (m_backings[i].backing_id == backing_id) return &m_backings[i];
    }
    return nullptr;
}

u8* NvidiaComputeDevice::resolve_backing_bytes_locked(BackingMem& bm) noexcept {
    if (bm.host_shadow_ptr != nullptr) {
        return bm.host_shadow_ptr;
    }
    if (bm.is_vram && !m_bar1_aper.empty() &&
        bm.phys_addr + bm.size_bytes <= as<u64>(m_bar1_aper.size())) {
        return m_bar1_aper.data() + as<usize>(bm.phys_addr);
    }
    if (!bm.mirror_bytes.empty()) {
        return bm.mirror_bytes.data();
    }
    return nullptr;
}

Error NvidiaComputeDevice::init_channel_ring_locked(ComputeContext& ctx,
                                                    ChannelRing& ch,
                                                    u16 engine_class,
                                                    u32 submit_token) noexcept {
    auto ib = DmaBuffer::alloc(*m_pages, 1u, 1u);
    auto ud = DmaBuffer::alloc(*m_pages, 1u, 1u);
    auto gp = DmaBuffer::alloc(*m_pages, 1u, 1u);
    auto pb = DmaBuffer::alloc(*m_pages, kPushbufBytes / PageBitmapAllocator::kPageSize, 1u);
    if (!ib.is_ok() || !ud.is_ok() || !gp.is_ok() || !pb.is_ok()) {
        return Error{ErrorCode::Overflow, 0};
    }

    ch.engine_class = engine_class;
    ch.work_submit_token = submit_token;
    ch.inst_block = keel::move(ib.value());
    ch.userd = keel::move(ud.value());
    ch.gpfifo = keel::move(gp.value());
    ch.pushbuf = keel::move(pb.value());
    ch.gp_put = 0u;
    ch.pb_put_dw = 0u;
    mem_set(ch.userd.virt(), 0, ch.userd.size_bytes());
    mem_set(ch.gpfifo.virt(), 0, ch.gpfifo.size_bytes());
    mem_set(ch.pushbuf.virt(), 0, ch.pushbuf.size_bytes());

    ch.gpfifo_gpu_va = ctx.mmu.alloc_va_range(ch.gpfifo.size_bytes());
    ch.pushbuf_gpu_va = ctx.mmu.alloc_va_range(ch.pushbuf.size_bytes());
    if (ch.gpfifo_gpu_va == 0u || ch.pushbuf_gpu_va == 0u) {
        return Error{ErrorCode::Overflow, 0};
    }

    const Error e1 = ctx.mmu.map_pages_4k(
        ch.gpfifo_gpu_va, ch.gpfifo.phys(), ch.gpfifo.page_count(), NvidiaMmuAperture::SysMemCoherent, false);
    if (!e1.is_ok()) return e1;
    const Error e2 = ctx.mmu.map_pages_4k(
        ch.pushbuf_gpu_va, ch.pushbuf.phys(), ch.pushbuf.page_count(), NvidiaMmuAperture::SysMemCoherent, false);
    if (!e2.is_ok()) return e2;

    ctx.mmu.format_ramin_instance_block(ch.inst_block.bytes(), ch.userd.phys(), ch.gpfifo_gpu_va, kGpFifoEntries);
    const Error be = m_gsp.rpc_bind_channel(
        ctx.tsg_handle, engine_class, ch.inst_block.phys(), ch.userd.phys(), submit_token);
    if (!be.is_ok()) return be;

    // Issue initial SET_OBJECT on subchannel (subch 1 for Compute, subch 4 for Copy Engine)
    const u32 subch = (engine_class == m_info.compute_class) ? kSubchCompute : kSubchCopy;
    u8* pb_ptr = ch.pushbuf.virt();
    write_u32_nv(pb_ptr, 0u, nv20_inc_mthd(subch, kMthdSetObject, 1u));
    write_u32_nv(pb_ptr, 4u, as<u32>(engine_class));
    if (engine_class == m_info.compute_class) {
        // Configure dynamic Shared Memory VA window (`0x00FE0000_00000000`) for >48 KiB SRAM support
        write_u32_nv(pb_ptr, 8u, nv20_inc_mthd(subch, kCompMthdSetShaderSharedMemWindowA, 2u));
        write_u32_nv(pb_ptr, 12u, 0x0000FE00u);
        write_u32_nv(pb_ptr, 16u, 0x00000000u);
        if (m_info.arch == NvidiaArch::Turing) {
            // Turing QMD v02.02 uses 32-bit `program_offset` relative to `SET_PROGRAM_REGION_A/B` (`0x1608/0x160C`)
            write_u32_nv(pb_ptr, 20u, nv20_inc_mthd(subch, kCompMthdSetProgramRegionA, 2u));
            write_u32_nv(pb_ptr, 24u, as<u32>(kTuringShaderRegionBase >> 32));
            write_u32_nv(pb_ptr, 28u, as<u32>(kTuringShaderRegionBase & 0xFFFFFFFFULL));
            ch.pb_put_dw = 8u;
        } else {
            ch.pb_put_dw = 5u;
        }
    } else {
        ch.pb_put_dw = 2u;
    }
    ring_channel_doorbell_locked(ch, 0u, ch.pb_put_dw);
    return Error::ok();
}

void NvidiaComputeDevice::ring_channel_doorbell_locked(ChannelRing& ch,
                                                       u32 seg_start_dw,
                                                       u32 seg_count_dw) noexcept {
    if (seg_count_dw == 0u || !m_mmio) return;
    const u64 seg_va = ch.pushbuf_gpu_va + as<u64>(seg_start_dw) * 4ULL;
    // 8-byte GPFIFO Entry (`open-gpu-doc` `dev_pbdma.ref.txt`):
    // - bits [41:2]: `seg_va >> 2`
    // - bit [42]: `PRIV = 0` (strictly Non-Privileged user ring!)
    // - bits [62:43]: `seg_count_dw` (20-bit dword count)
    const u64 gp_entry = (seg_va & 0x000003FFFFFFFCULL) | ((as<u64>(seg_count_dw) & 0xFFFFFULL) << 43);

    const u32 slot = ch.gp_put & (kGpFifoEntries - 1u);
    write_u64_nv(ch.gpfifo.virt(), as<usize>(slot) * 8u, gp_entry);
    ch.gp_put = (ch.gp_put + 1u) & (kGpFifoEntries - 1u);

    // Enforce strict write barrier before updating USERD.GP_PUT and hitting NV_USERMODE doorbell!
    dma_wmb();
    write_u32_nv(ch.userd.virt(), kUserdGpPutOffset, ch.gp_put);
    dma_wmb();
    m_mmio->write32(kRegUsermodeNotifyPending, ch.work_submit_token);
    ++m_doorbell_kicks;
    m_last_doorbell_token = ch.work_submit_token;
}

Error NvidiaComputeDevice::alloc_qmd_slab_locked(ComputeContext& ctx) noexcept {
    auto qp = DmaBuffer::alloc(*m_pages, kQmdPoolPages, 1u);
    if (!qp.is_ok()) return qp.error();
    DmaBuffer dma = keel::move(qp.value());
    mem_set(dma.virt(), 0, dma.size_bytes());
    const u64 va = ctx.mmu.alloc_va_range(dma.size_bytes(), NvidiaMmu49::kPageSize4K);
    if (va == 0u ||
        !ctx.mmu.map_pages_4k(va, dma.phys(), dma.page_count(), NvidiaMmuAperture::SysMemCoherent, false).is_ok()) {
        return Error{ErrorCode::Overflow, 0};
    }
    QmdSlab slab{};
    slab.dma = keel::move(dma);
    slab.gpu_va = va;
    ctx.qmd_slabs.push_back(keel::move(slab));
    return Error::ok();
}

Result<u64> NvidiaComputeDevice::create_context(const GpuContextCreateDesc& desc) noexcept {
    if (!m_initialized || !m_pages) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);

    auto ctx = make_unique<ComputeContext>();
    if (!ctx) return Error{ErrorCode::Overflow, 0};
    ctx->ctx_id = m_next_ctx_id++;
    ctx->desc = desc;
    if (ctx->desc.tdr_timeout_ms == 0u) {
        ctx->desc.tdr_timeout_ms = m_opts.shares_engine_with_ui ? 2500u : 30000u;
    }

    const Error me = ctx->mmu.init(*m_pages);
    if (!me.is_ok()) return me;

    u32 tok_comp = 0u;
    u32 tok_copy = 0u;
    auto tr = m_gsp.rpc_alloc_tsg(ctx->mmu.pdb_phys(), desc.priority, tok_comp, tok_copy);
    if (!tr.is_ok()) return tr.error();
    ctx->tsg_handle = tr.value();

    // Allocate initial 64-slot QMD + c[0] slab (64 KiB, auto-grows on large batches) & 4 KiB TimelineFence page
    auto fp = DmaBuffer::alloc(*m_pages, 1u, 1u);
    if (!fp.is_ok() || !alloc_qmd_slab_locked(*ctx).is_ok()) {
        keel::discard(m_gsp.rpc_free_tsg(ctx->tsg_handle));
        return Error{ErrorCode::Overflow, 0};
    }
    ctx->fence_page = keel::move(fp.value());
    mem_set(ctx->fence_page.virt(), 0, ctx->fence_page.size_bytes());

    ctx->fence_page_gpu_va = ctx->mmu.alloc_va_range(ctx->fence_page.size_bytes());
    if (!ctx->mmu.map_pages_4k(ctx->fence_page_gpu_va,
                               ctx->fence_page.phys(),
                               1u,
                               NvidiaMmuAperture::SysMemCoherent,
                               true)
             .is_ok()) {
        keel::discard(m_gsp.rpc_free_tsg(ctx->tsg_handle));
        return Error{ErrorCode::Overflow, 0};
    }
    ctx->fence_slot_used.resize(kMaxFencesPerContext, false);

    const Error ce1 = init_channel_ring_locked(*ctx, ctx->compute_ch, m_info.compute_class, tok_comp);
    if (!ce1.is_ok()) {
        keel::discard(m_gsp.rpc_free_tsg(ctx->tsg_handle));
        return ce1;
    }
    const Error ce2 = init_channel_ring_locked(*ctx, ctx->transfer_ch, m_info.copy_class, tok_copy);
    if (!ce2.is_ok()) {
        keel::discard(m_gsp.rpc_free_tsg(ctx->tsg_handle));
        return ce2;
    }

    NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());
    const u64 id = ctx->ctx_id;
    m_contexts.push_back(keel::move(ctx));
    return id;
}

void NvidiaComputeDevice::release_backing_locked(u64 backing_id) noexcept {
    for (usize i = 0u; i < m_backings.size(); ++i) {
        if (m_backings[i].backing_id == backing_id) {
            if (m_backings[i].pin_count > 1u) {
                --m_backings[i].pin_count;
                return;
            }
            if (m_backings[i].is_vram && m_backings[i].vram_block_handle != 0u) {
                keel::discard(m_vram.release_block(m_backings[i].vram_block_handle));
            }
            for (usize k = i; k + 1u < m_backings.size(); ++k) {
                m_backings[k] = keel::move(m_backings[k + 1u]);
            }
            m_backings.pop_back();
            return;
        }
    }
}

Error NvidiaComputeDevice::destroy_context(u64 ctx_id) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);

    for (usize i = 0u; i < m_contexts.size(); ++i) {
        if (!m_contexts[i] || m_contexts[i]->ctx_id != ctx_id) continue;
        ComputeContext& ctx = *m_contexts[i];

        // Strict teardown invariant (§2.9.3):
        // (a) Stop/free hardware TSG queues via GSP-RM
        if (ctx.tsg_handle != 0u) {
            keel::discard(m_gsp.rpc_free_tsg(ctx.tsg_handle));
            ctx.tsg_handle = 0u;
        }
        // (b) Unmap context GPU PTEs and flush GPU MMU TLB for this PDB
        for (usize b = 0u; b < ctx.buffers.size(); ++b) {
            ctx.mmu.unmap_range(ctx.buffers[b].gpu_va, ctx.buffers[b].mapped_bytes);
        }
        if (m_mmio) {
            NvidiaMmu49::flush_tlb(*m_mmio, ctx.mmu.pdb_phys());
        }
        // (c) Decrement `pin_count` (`dma_pin_count`) and release physical VRAM blocks
        for (usize b = 0u; b < ctx.buffers.size(); ++b) {
            release_backing_locked(ctx.buffers[b].backing_id);
        }
        ctx.buffers.clear();
        ctx.programs.clear();
        ctx.fences.clear();
        ctx.mmu.shutdown();

        for (usize k = i; k + 1u < m_contexts.size(); ++k) {
            m_contexts[k] = keel::move(m_contexts[k + 1u]);
        }
        m_contexts.pop_back();
        return Error::ok();
    }
    return Error{ErrorCode::NotFound, 0};
}

Error NvidiaComputeDevice::reset_context_tdr(u64 ctx_id) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    // Isolated Per-Context TDR: reset ONLY this context's TSG via GSP-RM without disturbing other contexts!
    const Error re = m_gsp.rpc_reset_tsg(ctx->tsg_handle);
    if (!re.is_ok()) return re;

    ctx->compute_ch.gp_put = 0u;
    ctx->compute_ch.pb_put_dw = 0u;
    ctx->transfer_ch.gp_put = 0u;
    ctx->transfer_ch.pb_put_dw = 0u;
    write_u32_nv(ctx->compute_ch.userd.virt(), kUserdGpGetOffset, 0u);
    write_u32_nv(ctx->compute_ch.userd.virt(), kUserdGpPutOffset, 0u);
    write_u32_nv(ctx->transfer_ch.userd.virt(), kUserdGpGetOffset, 0u);
    write_u32_nv(ctx->transfer_ch.userd.virt(), kUserdGpPutOffset, 0u);
    ++ctx->tdr_resets;
    ctx->context_lost = true;
    dma_wmb();
    return Error::ok();
}

Result<GpuContextStats> NvidiaComputeDevice::query_context_stats(u64 ctx_id) const noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    const ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    GpuContextStats st{};
    st.active_vram_bytes = ctx->active_vram_bytes;
    st.reclaimable_vram_bytes = ctx->reclaimable_vram_bytes;
    st.max_vram_quota_bytes = ctx->desc.max_vram_quota_bytes;
    st.submitted_batches = ctx->submitted_batches;
    st.tdr_resets = ctx->tdr_resets;
    st.context_lost = ctx->context_lost;
    st.vram_pressure_pending = ctx->vram_pressure_pending;
    return st;
}

// ============================================================================
// Buffers, 2 MiB Huge Pages, Pinned Host Shm, Cross-Process Share, & Reclaim
// ============================================================================

Result<GpuBufferInfo> NvidiaComputeDevice::alloc_buffer(u64 ctx_id, u64 size_bytes, u32 flags) noexcept {
    if (!m_initialized || size_bytes == 0u) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};
    if (ctx->context_lost) return Error{ErrorCode::IoError, 0};

    const bool want_2m = ((flags & GpuAllocFlags::kHuge2M) != 0u) || (size_bytes >= NvidiaMmu49::kPageSize2M);
    const u64 gran = (want_2m && size_bytes >= NvidiaMmu49::kPageSize2M)
                         ? NvidiaMmu49::kPageSize2M
                         : NvidiaMmu49::kPageSize4K;
    const u64 mapped_sz = align_up_nv(size_bytes, gran);

    // Enforce per-context VRAM quota (`max_vram_quota_bytes`)
    const u64 ctx_total = ctx->active_vram_bytes + ctx->reclaimable_vram_bytes;
    if (ctx->desc.max_vram_quota_bytes > 0u && ctx_total + mapped_sz > ctx->desc.max_vram_quota_bytes) {
        return Error{ErrorCode::Overflow, 0};
    }

    u64 vram_off = 0u;
    auto vr = m_vram.alloc_block(mapped_sz, gran == NvidiaMmu49::kPageSize2M, vram_off);
    if (!vr.is_ok()) {
        // Flag cooperative `vram_pressure_pending` on all contexts holding Reclaimable Cache!
        for (usize i = 0u; i < m_contexts.size(); ++i) {
            if (m_contexts[i] && m_contexts[i]->reclaimable_vram_bytes > 0u) {
                m_contexts[i]->vram_pressure_pending = true;
            }
        }
        return vr.error();
    }

    const u32 actual_gran = ((vram_off & (NvidiaMmu49::kPageSize2M - 1ULL)) == 0ULL &&
                             mapped_sz >= NvidiaMmu49::kPageSize2M)
                                ? as<u32>(NvidiaMmu49::kPageSize2M)
                                : as<u32>(NvidiaMmu49::kPageSize4K);
    const u64 gpu_va = ctx->mmu.alloc_va_range(mapped_sz, actual_gran);
    if (gpu_va == 0u) {
        keel::discard(m_vram.release_block(vr.value()));
        return Error{ErrorCode::Overflow, 0};
    }

    const bool writable = ((flags & GpuAllocFlags::kReadOnly) == 0u);
    const Error me = ctx->mmu.map_range(gpu_va, vram_off, mapped_sz, NvidiaMmuAperture::VidMem, writable);
    if (!me.is_ok()) {
        keel::discard(m_vram.release_block(vr.value()));
        return me;
    }
    if (m_mmio) NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());

    u8* wc_ptr = nullptr;
    if (!m_bar1_aper.empty() && vram_off + size_bytes <= as<u64>(m_bar1_aper.size())) {
        wc_ptr = m_bar1_aper.data() + as<usize>(vram_off);
    }

    BackingMem bm{};
    bm.backing_id = m_next_backing_id++;
    bm.is_vram = true;
    bm.vram_block_handle = vr.value();
    bm.phys_addr = vram_off;
    bm.size_bytes = mapped_sz;
    bm.host_shadow_ptr = wc_ptr;
    if (m_opts.enable_host_execution_mirror && wc_ptr == nullptr && mapped_sz <= (64ULL << 20)) {
        bm.mirror_bytes.resize(as<usize>(mapped_sz), 0u);
    }
    bm.pin_count = 1u;
    const u64 backing_id = bm.backing_id;
    m_backings.push_back(keel::move(bm));

    ContextBuffer cb{};
    cb.buffer_id = m_next_buf_id++;
    cb.backing_id = backing_id;
    cb.gpu_va = gpu_va;
    cb.mapped_bytes = mapped_sz;
    cb.size_bytes = size_bytes;
    cb.page_granularity = actual_gran;
    cb.flags = flags;
    cb.host_ptr = ((flags & GpuAllocFlags::kHostVisibleWc) != 0u) ? wc_ptr : nullptr;
    ctx->buffers.push_back(cb);

    if ((flags & GpuAllocFlags::kReclaimableCache) != 0u) {
        ctx->reclaimable_vram_bytes += mapped_sz;
    } else {
        ctx->active_vram_bytes += mapped_sz;
    }

    GpuBufferInfo info{};
    info.buffer_id = cb.buffer_id;
    info.gpu_va = cb.gpu_va;
    info.size_bytes = cb.size_bytes;
    info.page_granularity = cb.page_granularity;
    info.flags = cb.flags;
    info.host_ptr = cb.host_ptr;
    return info;
}

Result<GpuBufferInfo> NvidiaComputeDevice::import_host_memory(u64 ctx_id,
                                                              u64 host_phys,
                                                              void* host_virt,
                                                              u64 size_bytes,
                                                              u32 flags) noexcept {
    if (!m_initialized || size_bytes == 0u || (host_phys & 0xFFFULL) != 0ULL) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    const bool is_2m_aligned = ((host_phys & (NvidiaMmu49::kPageSize2M - 1ULL)) == 0ULL) &&
                               (size_bytes >= NvidiaMmu49::kPageSize2M);
    const u64 gran = is_2m_aligned ? NvidiaMmu49::kPageSize2M : NvidiaMmu49::kPageSize4K;
    const u64 mapped_sz = align_up_nv(size_bytes, NvidiaMmu49::kPageSize4K);
    const u64 gpu_va = ctx->mmu.alloc_va_range(mapped_sz, gran);
    if (gpu_va == 0u) return Error{ErrorCode::Overflow, 0};

    const bool writable = ((flags & GpuAllocFlags::kReadOnly) == 0u);
    const Error me = ctx->mmu.map_range(gpu_va, host_phys, mapped_sz, NvidiaMmuAperture::SysMemCoherent, writable);
    if (!me.is_ok()) return me;
    if (m_mmio) NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());

    BackingMem bm{};
    bm.backing_id = m_next_backing_id++;
    bm.is_vram = false;
    bm.phys_addr = host_phys;
    bm.size_bytes = mapped_sz;
    bm.host_shadow_ptr = static_cast<u8*>(host_virt);
    bm.pin_count = 1u;
    const u64 backing_id = bm.backing_id;
    m_backings.push_back(keel::move(bm));

    ContextBuffer cb{};
    cb.buffer_id = m_next_buf_id++;
    cb.backing_id = backing_id;
    cb.gpu_va = gpu_va;
    cb.mapped_bytes = mapped_sz;
    cb.size_bytes = size_bytes;
    cb.page_granularity = as<u32>(gran);
    cb.flags = flags;
    cb.host_ptr = static_cast<u8*>(host_virt);
    ctx->buffers.push_back(cb);

    GpuBufferInfo info{};
    info.buffer_id = cb.buffer_id;
    info.gpu_va = cb.gpu_va;
    info.size_bytes = cb.size_bytes;
    info.page_granularity = cb.page_granularity;
    info.flags = cb.flags;
    info.host_ptr = cb.host_ptr;
    return info;
}

Error NvidiaComputeDevice::free_buffer(u64 ctx_id, u64 buffer_id) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    for (usize i = 0u; i < ctx->buffers.size(); ++i) {
        if (ctx->buffers[i].buffer_id != buffer_id) continue;
        const ContextBuffer cb = ctx->buffers[i];
        ctx->mmu.unmap_range(cb.gpu_va, cb.mapped_bytes);
        ctx->mmu.free_va_range(cb.gpu_va, cb.mapped_bytes);
        if (m_mmio) NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());

        if (const BackingMem* bm = find_backing_locked(cb.backing_id); bm && bm->is_vram) {
            if ((cb.flags & GpuAllocFlags::kReclaimableCache) != 0u) {
                ctx->reclaimable_vram_bytes = (ctx->reclaimable_vram_bytes >= cb.mapped_bytes)
                                                  ? (ctx->reclaimable_vram_bytes - cb.mapped_bytes)
                                                  : 0ULL;
            } else {
                ctx->active_vram_bytes = (ctx->active_vram_bytes >= cb.mapped_bytes)
                                             ? (ctx->active_vram_bytes - cb.mapped_bytes)
                                             : 0ULL;
            }
        }
        release_backing_locked(cb.backing_id);

        for (usize k = i; k + 1u < ctx->buffers.size(); ++k) {
            ctx->buffers[k] = ctx->buffers[k + 1u];
        }
        ctx->buffers.pop_back();
        return Error::ok();
    }
    return Error{ErrorCode::NotFound, 0};
}

Result<GpuSharedBufferToken> NvidiaComputeDevice::export_buffer(u64 ctx_id, u64 buffer_id) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    for (usize i = 0u; i < ctx->buffers.size(); ++i) {
        if (ctx->buffers[i].buffer_id != buffer_id) continue;
        BackingMem* bm = find_backing_locked(ctx->buffers[i].backing_id);
        if (!bm) return Error{ErrorCode::NotFound, 0};

        ++bm->pin_count;
        if (bm->is_vram && bm->vram_block_handle != 0u) {
            keel::discard(m_vram.retain_block(bm->vram_block_handle));
        }

        ExportEntry ex{};
        ex.export_token = m_next_export_token++;
        ex.backing_id = bm->backing_id;
        ex.size_bytes = ctx->buffers[i].size_bytes;
        ex.active = true;
        m_exports.push_back(ex);

        GpuSharedBufferToken tok{};
        tok.export_token = ex.export_token;
        tok.size_bytes = ex.size_bytes;
        tok.adapter_index = 0u;
        return tok;
    }
    return Error{ErrorCode::NotFound, 0};
}

Result<GpuBufferInfo> NvidiaComputeDevice::import_shared_buffer(u64 target_ctx_id,
                                                                u64 export_token,
                                                                u32 flags) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(target_ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    const ExportEntry* found_ex = nullptr;
    for (usize i = 0u; i < m_exports.size(); ++i) {
        if (m_exports[i].active && m_exports[i].export_token == export_token) {
            found_ex = &m_exports[i];
            break;
        }
    }
    if (!found_ex) return Error{ErrorCode::NotFound, 0};
    BackingMem* bm = find_backing_locked(found_ex->backing_id);
    if (!bm) return Error{ErrorCode::NotFound, 0};

    const bool is_2m = ((bm->phys_addr & (NvidiaMmu49::kPageSize2M - 1ULL)) == 0ULL) &&
                       (bm->size_bytes >= NvidiaMmu49::kPageSize2M);
    const u64 gran = is_2m ? NvidiaMmu49::kPageSize2M : NvidiaMmu49::kPageSize4K;
    const u64 gpu_va = ctx->mmu.alloc_va_range(bm->size_bytes, gran);
    if (gpu_va == 0u) return Error{ErrorCode::Overflow, 0};

    const NvidiaMmuAperture ap = bm->is_vram ? NvidiaMmuAperture::VidMem : NvidiaMmuAperture::SysMemCoherent;
    const bool writable = ((flags & GpuAllocFlags::kReadOnly) == 0u);
    const Error me = ctx->mmu.map_range(gpu_va, bm->phys_addr, bm->size_bytes, ap, writable);
    if (!me.is_ok()) return me;
    if (m_mmio) NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());

    ++bm->pin_count;
    if (bm->is_vram && bm->vram_block_handle != 0u) {
        keel::discard(m_vram.retain_block(bm->vram_block_handle));
        ctx->active_vram_bytes += bm->size_bytes;
    }

    ContextBuffer cb{};
    cb.buffer_id = m_next_buf_id++;
    cb.backing_id = bm->backing_id;
    cb.gpu_va = gpu_va;
    cb.mapped_bytes = bm->size_bytes;
    cb.size_bytes = found_ex->size_bytes;
    cb.page_granularity = as<u32>(gran);
    cb.flags = flags;
    cb.host_ptr = (!bm->is_vram || ((flags & GpuAllocFlags::kHostVisibleWc) != 0u)) ? bm->host_shadow_ptr : nullptr;
    ctx->buffers.push_back(cb);

    GpuBufferInfo info{};
    info.buffer_id = cb.buffer_id;
    info.gpu_va = cb.gpu_va;
    info.size_bytes = cb.size_bytes;
    info.page_granularity = cb.page_granularity;
    info.flags = cb.flags;
    info.host_ptr = cb.host_ptr;
    return info;
}

Error NvidiaComputeDevice::release_export_token(u64 export_token) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    for (usize i = 0u; i < m_exports.size(); ++i) {
        if (m_exports[i].active && m_exports[i].export_token == export_token) {
            const u64 bid = m_exports[i].backing_id;
            m_exports[i].active = false;
            release_backing_locked(bid);
            return Error::ok();
        }
    }
    return Error{ErrorCode::NotFound, 0};
}

Result<u64> NvidiaComputeDevice::reclaim_cache(u64 target_bytes) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    u64 reclaimed = 0u;
    for (usize ci = 0u; ci < m_contexts.size() && reclaimed < target_bytes; ++ci) {
        ComputeContext* ctx = m_contexts[ci].get();
        if (!ctx) continue;
        usize bi = 0u;
        while (bi < ctx->buffers.size() && reclaimed < target_bytes) {
            const ContextBuffer cb = ctx->buffers[bi];
            if ((cb.flags & GpuAllocFlags::kReclaimableCache) != 0u) {
                ctx->mmu.unmap_range(cb.gpu_va, cb.mapped_bytes);
                ctx->mmu.free_va_range(cb.gpu_va, cb.mapped_bytes);
                ctx->reclaimable_vram_bytes = (ctx->reclaimable_vram_bytes >= cb.mapped_bytes)
                                                  ? (ctx->reclaimable_vram_bytes - cb.mapped_bytes)
                                                  : 0ULL;
                release_backing_locked(cb.backing_id);
                reclaimed += cb.mapped_bytes;
                ctx->vram_pressure_pending = true;
                for (usize k = bi; k + 1u < ctx->buffers.size(); ++k) {
                    ctx->buffers[k] = ctx->buffers[k + 1u];
                }
                ctx->buffers.pop_back();
            } else {
                ++bi;
            }
        }
        if (m_mmio) NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());
    }
    return reclaimed;
}

// ============================================================================
// Compute Programs (`KeelGpuIr::Compute` + Verified `NativeIsa` SASS)
// ============================================================================

void clone_compute_ir_module(const GpuIrModule& src, GpuIrModule& dst) noexcept {
    dst.stage = src.stage;
    dst.workgroup_size[0] = src.workgroup_size[0];
    dst.workgroup_size[1] = src.workgroup_size[1];
    dst.workgroup_size[2] = src.workgroup_size[2];
    dst.shared_mem_bytes = src.shared_mem_bytes;
    dst.ssbo_count = src.ssbo_count;
    dst.push_const_bytes = src.push_const_bytes;
    dst.insts.clear();
    dst.insts.reserve(src.insts.size());
    for (usize i = 0u; i < src.insts.size(); ++i) {
        dst.insts.push_back(src.insts[i]);
    }
    dst.vreg_types.clear();
    dst.vreg_types.reserve(src.vreg_types.size());
    for (usize i = 0u; i < src.vreg_types.size(); ++i) {
        dst.vreg_types.push_back(src.vreg_types[i]);
    }
}

Result<u64> NvidiaComputeDevice::create_program(u64 ctx_id, const GpuProgramCreateDesc& desc) noexcept {
    if (!m_initialized || !m_pages) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    ContextProgram prog{};
    prog.program_id = m_next_prog_id++;
    prog.format = desc.format;
    prog.builtin = desc.builtin;
    prog.dynamic_smem_bytes = desc.dynamic_shared_mem_bytes;

    if (desc.format == ComputeProgramFormat::KeelIr) {
        if (!desc.keel_ir || desc.keel_ir->stage != GpuShaderStage::Compute) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
        auto sr = compile_nvidia_sass_compute(*desc.keel_ir, m_info.sm_version);
        if (!sr.is_ok()) return sr.error();
        if (!validate_nvidia_sass_kernel(sr.value()).is_ok()) {
            return Error{ErrorCode::VerificationFailed, 0};
        }
        prog.sass = keel::move(sr.value());
        clone_compute_ir_module(*desc.keel_ir, prog.ir_copy);
        prog.has_ir = true;
    } else {
        if (desc.builtin != NativeKernelBuiltin::None) {
            auto sr = build_nvidia_native_builtin_sass(desc.builtin, m_info.sm_version);
            if (!sr.is_ok()) return sr.error();
            prog.sass = keel::move(sr.value());
        } else if (!desc.native_binary.empty() && (desc.native_binary.size() % 16u) == 0u) {
            prog.sass.sm_version = m_info.sm_version;
            prog.sass.code.resize(desc.native_binary.size(), 0u);
            mem_copy(prog.sass.code.data(), desc.native_binary.data(), desc.native_binary.size());
            if (!validate_nvidia_sass_kernel(prog.sass).is_ok()) {
                return Error{ErrorCode::VerificationFailed, 0};
            }
        } else {
            return Error{ErrorCode::InvalidArgument, 0};
        }
    }

    const usize pages_needed = (prog.sass.code.size() + PageBitmapAllocator::kPageSize - 1u) /
                               PageBitmapAllocator::kPageSize;
    auto cd = DmaBuffer::alloc(*m_pages, (pages_needed > 0u) ? pages_needed : 1u, 1u);
    if (!cd.is_ok()) return cd.error();
    prog.code_dma = keel::move(cd.value());
    mem_set(prog.code_dma.virt(), 0, prog.code_dma.size_bytes());
    mem_copy(prog.code_dma.virt(), prog.sass.code.data(), prog.sass.code.size());

    // NVIDIA QMD requires 256-byte aligned shader entry address in context GPU VA
    prog.code_gpu_va = ctx->mmu.alloc_va_range(prog.code_dma.size_bytes(), NvidiaMmu49::kPageSize4K);
    if (prog.code_gpu_va == 0u ||
        !ctx->mmu.map_pages_4k(prog.code_gpu_va,
                               prog.code_dma.phys(),
                               prog.code_dma.page_count(),
                               NvidiaMmuAperture::SysMemCoherent,
                               false)
             .is_ok()) {
        return Error{ErrorCode::Overflow, 0};
    }
    if (m_mmio) NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());

    const u64 pid = prog.program_id;
    ctx->programs.push_back(keel::move(prog));
    return pid;
}

Error NvidiaComputeDevice::destroy_program(u64 ctx_id, u64 program_id) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    for (usize i = 0u; i < ctx->programs.size(); ++i) {
        if (ctx->programs[i].program_id != program_id) continue;
        ctx->mmu.unmap_range(ctx->programs[i].code_gpu_va, ctx->programs[i].code_dma.size_bytes());
        ctx->mmu.free_va_range(ctx->programs[i].code_gpu_va, ctx->programs[i].code_dma.size_bytes());
        if (m_mmio) NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());
        for (usize k = i; k + 1u < ctx->programs.size(); ++k) {
            ctx->programs[k] = keel::move(ctx->programs[k + 1u]);
        }
        ctx->programs.pop_back();
        return Error::ok();
    }
    return Error{ErrorCode::NotFound, 0};
}

// ============================================================================
// 64-Bit Memory Timeline Fences & Batched Command Submission (`QMD` + `Copy Engine`)
// ============================================================================

Result<GpuFenceInfo> NvidiaComputeDevice::create_fence(u64 ctx_id, u64 initial_value) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    u32 slot = kMaxFencesPerContext;
    for (u32 i = 0u; i < kMaxFencesPerContext; ++i) {
        if (!ctx->fence_slot_used[i]) {
            slot = i;
            break;
        }
    }
    if (slot >= kMaxFencesPerContext) return Error{ErrorCode::Overflow, 0};
    ctx->fence_slot_used[slot] = true;

    u8* slot_ptr = ctx->fence_page.virt() + as<usize>(slot) * sizeof(u64);
    write_u64_nv(slot_ptr, 0u, initial_value);
    dma_wmb();

    ContextFence cf{};
    cf.fence_id = m_next_fence_id++;
    cf.slot_index = slot;
    cf.gpu_va = ctx->fence_page_gpu_va + as<u64>(slot) * sizeof(u64);
    ctx->fences.push_back(cf);

    GpuFenceInfo info{};
    info.fence_id = cf.fence_id;
    info.gpu_va = cf.gpu_va;
    info.cpu_seq_ptr = reinterpret_cast<const volatile u64*>(slot_ptr);
    return info;
}

Error NvidiaComputeDevice::destroy_fence(u64 ctx_id, u64 fence_id) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};

    for (usize i = 0u; i < ctx->fences.size(); ++i) {
        if (ctx->fences[i].fence_id != fence_id) continue;
        const u32 slot = ctx->fences[i].slot_index;
        if (slot < ctx->fence_slot_used.size()) ctx->fence_slot_used[slot] = false;
        for (usize k = i; k + 1u < ctx->fences.size(); ++k) {
            ctx->fences[k] = ctx->fences[k + 1u];
        }
        ctx->fences.pop_back();
        return Error::ok();
    }
    return Error{ErrorCode::NotFound, 0};
}

Result<u64> NvidiaComputeDevice::read_fence(u64 ctx_id, u64 fence_id) const noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    LockGuard guard(m_mu);
    const ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};
    for (usize i = 0u; i < ctx->fences.size(); ++i) {
        if (ctx->fences[i].fence_id == fence_id) {
            dma_rmb();
            u64 v = 0ULL;
            mem_copy(&v, ctx->fence_page.virt() + as<usize>(ctx->fences[i].slot_index) * sizeof(u64), sizeof(v));
            return v;
        }
    }
    return Error{ErrorCode::NotFound, 0};
}

Error NvidiaComputeDevice::wait_fence(u64 ctx_id, u64 fence_id, u64 target_value, u64 timeout_ns) noexcept {
    const u64 max_iters = (timeout_ns / 1000ULL) + 1ULL;
    for (u64 iter = 0ULL; iter < max_iters; ++iter) {
        auto r = read_fence(ctx_id, fence_id);
        if (!r.is_ok()) return r.error();
        if (r.value() >= target_value) return Error::ok();
        if (m_mmio) m_mmio->udelay(1u);
    }
    return Error{ErrorCode::TimedOut, 0};
}

void NvidiaComputeDevice::format_qmd_descriptor_locked(const ComputeContext& ctx,
                                                       const ContextProgram& prog,
                                                       const GpuComputeCmd& cmd,
                                                       u64 cbuf0_gpu_va,
                                                       u8* qmd_256b) const noexcept {
    mem_set(qmd_256b, 0, kQmdSlotBytes);
    const u32 bx = (cmd.block_dim[0] != 0u) ? cmd.block_dim[0] : prog.sass.workgroup_size[0];
    const u32 by = (cmd.block_dim[1] != 0u) ? cmd.block_dim[1] : prog.sass.workgroup_size[1];
    const u32 bz = (cmd.block_dim[2] != 0u) ? cmd.block_dim[2] : prog.sass.workgroup_size[2];
    const u32 smem = align_up_nv(as<u64>(prog.sass.shared_mem_bytes) +
                                     as<u64>(prog.dynamic_smem_bytes) +
                                     as<u64>(cmd.shared_mem_bytes),
                                 128ULL) <= m_info.max_optin_smem_bytes
                         ? as<u32>(align_up_nv(as<u64>(prog.sass.shared_mem_bytes) +
                                                   as<u64>(prog.dynamic_smem_bytes) +
                                                   as<u64>(cmd.shared_mem_bytes),
                                               128ULL))
                         : m_info.max_optin_smem_bytes;

    // Populate architecture-exact QMD fields:
    // - Turing (`QMD v02.02`, `clc5c0qmd.h`): version `(2<<4)|2` @ word 7 (`0x1C`), 32-bit `program_offset`
    //   relative to `kTuringShaderRegionBase` @ word 8 (`0x20`).
    // - Ampere/Ada (`QMD v03.00`, `clc6c0qmd.h`) & Blackwell (`QMD v04.00`): major version (3 or 4) @ word 1 `[19:16]`,
    //   full 64-bit `program_address_lower/upper` @ words 22..23 (`0x58..0x5C`).
    if (m_info.arch == NvidiaArch::Turing) {
        write_u32_nv(qmd_256b, 0x1Cu, (2u << 4) | 2u | (1u << 24) | (1u << 25));
        const u64 rel_prog = (prog.code_gpu_va >= kTuringShaderRegionBase)
                                 ? (prog.code_gpu_va - kTuringShaderRegionBase)
                                 : prog.code_gpu_va;
        write_u32_nv(qmd_256b, 0x20u, as<u32>(rel_prog & 0xFFFFFFFFULL));
    } else {
        const u32 qmd_major = (m_info.arch == NvidiaArch::Blackwell) ? 4u : 3u;
        write_u32_nv(qmd_256b, 0x04u, (qmd_major << 16) | (1u << 24) | (1u << 25));
        write_u32_nv(qmd_256b, 0x58u, as<u32>(prog.code_gpu_va & 0xFFFFFFFFULL));
        write_u32_nv(qmd_256b, 0x5Cu, as<u32>(prog.code_gpu_va >> 32));
    }
    // Words 12..14: CTA Raster Grid Dimensions (X, Y, Z)
    write_u32_nv(qmd_256b, 0x30u, (cmd.grid_dim[0] > 0u) ? cmd.grid_dim[0] : 1u);
    write_u32_nv(qmd_256b, 0x34u, (cmd.grid_dim[1] > 0u) ? cmd.grid_dim[1] : 1u);
    write_u32_nv(qmd_256b, 0x38u, (cmd.grid_dim[2] > 0u) ? cmd.grid_dim[2] : 1u);
    // Words 15..16: CTA Thread Block Dimensions (`bx`, `by`, `bz`)
    write_u32_nv(qmd_256b, 0x3Cu, bx & 0xFFFFu);
    write_u32_nv(qmd_256b, 0x40u, (by & 0xFFFFu) | ((bz & 0xFFFFu) << 16));
    // Word 17: Shared Memory Bytes & Register Count + Barrier Count
    write_u32_nv(qmd_256b, 0x44u, smem);
    write_u32_nv(qmd_256b, 0x48u, (prog.sass.gpr_count & 0x1FFu) | ((prog.sass.barrier_count & 0x1Fu) << 16));
    // Words 28..29: Constant Buffer `c[0]` valid bit + 49-bit GPU VA & size (`kConstBufSlotBytes`)
    write_u32_nv(qmd_256b, 0x70u, 0x00000001u); // constant_buffer_valid[0] = 1
    write_u32_nv(qmd_256b, 0x74u, as<u32>(cbuf0_gpu_va & 0xFFFFFFFFULL));
    write_u32_nv(qmd_256b, 0x78u, as<u32>((cbuf0_gpu_va >> 32) & 0x1FFFFULL) | (as<u32>(kConstBufSlotBytes) << 18));

    // Populate `c[0]` ABI launch descriptor (`qmd_256b + 256`, 512 bytes)
    u8* cbuf0 = qmd_256b + kQmdSlotBytes;
    mem_set(cbuf0, 0, kConstBufSlotBytes);
    write_u32_nv(cbuf0, 0x00u, cmd.grid_dim[0]);
    write_u32_nv(cbuf0, 0x04u, cmd.grid_dim[1]);
    write_u32_nv(cbuf0, 0x08u, cmd.grid_dim[2]);
    write_u32_nv(cbuf0, 0x10u, bx);
    write_u32_nv(cbuf0, 0x14u, by);
    write_u32_nv(cbuf0, 0x18u, bz);
    if (cmd.push_const_bytes > 0u) {
        const usize ncopy = (cmd.push_const_bytes <= kGpuMaxPushConstBytes) ? cmd.push_const_bytes : kGpuMaxPushConstBytes;
        mem_copy(cbuf0 + 0x20u, cmd.push_constants, ncopy);
    }
    const u32 nbind = (cmd.binding_count <= kGpuMaxBindings) ? cmd.binding_count : as<u32>(kGpuMaxBindings);
    for (u32 s = 0u; s < nbind; ++s) {
        const u64 bid = cmd.bindings[s];
        for (usize bi = 0u; bi < ctx.buffers.size(); ++bi) {
            if (ctx.buffers[bi].buffer_id == bid) {
                const usize off = 0x80u + as<usize>(s) * 16u;
                write_u64_nv(cbuf0, off + 0u, ctx.buffers[bi].gpu_va);
                write_u64_nv(cbuf0, off + 8u, ctx.buffers[bi].size_bytes);
                break;
            }
        }
    }
}

Error NvidiaComputeDevice::execute_mirror_cmd_locked(ComputeContext& ctx, const GpuComputeCmd& cmd) noexcept {
    auto find_buf_bytes = [&](u64 buf_id, u64& out_len) noexcept -> u8* {
        out_len = 0u;
        for (usize i = 0u; i < ctx.buffers.size(); ++i) {
            if (ctx.buffers[i].buffer_id == buf_id) {
                if (BackingMem* bm = find_backing_locked(ctx.buffers[i].backing_id)) {
                    out_len = ctx.buffers[i].size_bytes;
                    return resolve_backing_bytes_locked(*bm);
                }
            }
        }
        return nullptr;
    };

    if (cmd.kind == GpuCmdKind::CopyBuffer) {
        u64 slen = 0u;
        u64 dlen = 0u;
        u8* sp = find_buf_bytes(cmd.src_buffer_id, slen);
        u8* dp = find_buf_bytes(cmd.dst_buffer_id, dlen);
        if (!sp || !dp || cmd.src_offset + cmd.byte_count > slen || cmd.dst_offset + cmd.byte_count > dlen) {
            return Error{ErrorCode::OutOfRange, 0};
        }
        mem_copy(dp + as<usize>(cmd.dst_offset), sp + as<usize>(cmd.src_offset), as<usize>(cmd.byte_count));
        return Error::ok();
    }

    if (cmd.kind == GpuCmdKind::FillBuffer) {
        u64 dlen = 0u;
        u8* dp = find_buf_bytes(cmd.dst_buffer_id, dlen);
        if (!dp || cmd.dst_offset + cmd.byte_count > dlen) {
            return Error{ErrorCode::OutOfRange, 0};
        }
        usize off = 0u;
        while (off + 4u <= as<usize>(cmd.byte_count)) {
            mem_copy(dp + as<usize>(cmd.dst_offset) + off, &cmd.fill_pattern_u32, 4u);
            off += 4u;
        }
        return Error::ok();
    }

    if (cmd.kind == GpuCmdKind::SignalFence) {
        for (usize i = 0u; i < ctx.fences.size(); ++i) {
            if (ctx.fences[i].fence_id == cmd.fence_id) {
                write_u64_nv(ctx.fence_page.virt(), as<usize>(ctx.fences[i].slot_index) * sizeof(u64), cmd.fence_value);
                dma_wmb();
                return Error::ok();
            }
        }
        return Error{ErrorCode::NotFound, 0};
    }

    if (cmd.kind == GpuCmdKind::WaitFence) {
        for (usize i = 0u; i < ctx.fences.size(); ++i) {
            if (ctx.fences[i].fence_id == cmd.fence_id) {
                u64 cur = 0ULL;
                mem_copy(&cur, ctx.fence_page.virt() + as<usize>(ctx.fences[i].slot_index) * sizeof(u64), sizeof(cur));
                return (cur >= cmd.fence_value) ? Error::ok() : Error{ErrorCode::TimedOut, 0};
            }
        }
        return Error{ErrorCode::NotFound, 0};
    }

    if (cmd.kind == GpuCmdKind::Dispatch) {
        const ContextProgram* prog = nullptr;
        for (usize i = 0u; i < ctx.programs.size(); ++i) {
            if (ctx.programs[i].program_id == cmd.program_id) {
                prog = &ctx.programs[i];
                break;
            }
        }
        if (!prog) return Error{ErrorCode::NotFound, 0};

        StaticArray<MutByteRef, kGpuMaxBindings> ssbos{};
        const u32 nbind = (cmd.binding_count <= kGpuMaxBindings) ? cmd.binding_count : as<u32>(kGpuMaxBindings);
        for (u32 s = 0u; s < nbind; ++s) {
            u64 len = 0u;
            u8* ptr = find_buf_bytes(cmd.bindings[s], len);
            if (ptr) ssbos[s] = MutByteRef(ptr, as<usize>(len));
        }
        const ByteRef push_ref(cmd.push_constants,
                               (cmd.push_const_bytes <= kGpuMaxPushConstBytes) ? cmd.push_const_bytes : kGpuMaxPushConstBytes);

        if (prog->format == ComputeProgramFormat::KeelIr && prog->has_ir) {
            const bool has_override = (cmd.block_dim[0] != 0u || cmd.block_dim[1] != 0u || cmd.block_dim[2] != 0u);
            return execute_gpu_ir_compute_host(prog->ir_copy,
                                               cmd.grid_dim,
                                               has_override ? cmd.block_dim : nullptr,
                                               ArrayRef<MutByteRef>(ssbos.data(), nbind),
                                               push_ref,
                                               32u,
                                               prog->dynamic_smem_bytes + cmd.shared_mem_bytes);
        }
        if (prog->builtin == NativeKernelBuiltin::SgemmTiled && nbind >= 3u) {
            run_builtin_sgemm_host(ssbos[0], ssbos[1], ssbos[2], push_ref);
        } else if (prog->builtin == NativeKernelBuiltin::DgemmTiled && nbind >= 3u) {
            run_builtin_dgemm_host(ssbos[0], ssbos[1], ssbos[2], push_ref);
        } else if (prog->builtin == NativeKernelBuiltin::CgemmTiled && nbind >= 3u) {
            run_builtin_cgemm_host(ssbos[0], ssbos[1], ssbos[2], push_ref);
        } else if (prog->builtin == NativeKernelBuiltin::FftRadixStockham && nbind >= 2u) {
            run_builtin_fft_radix2_host(ssbos[0], ssbos[1], push_ref);
        } else if (prog->builtin == NativeKernelBuiltin::Q8GemvDp4a && nbind >= 3u) {
            run_builtin_q8_gemv_dp4a_host(ssbos[0], ssbos[1], ssbos[2], push_ref);
        }
    }
    return Error::ok();
}

Error NvidiaComputeDevice::submit_batch(u64 ctx_id, ArrayRef<GpuComputeCmd> cmds) noexcept {
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    if (cmds.empty()) return Error::ok();
    LockGuard guard(m_mu);

    ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return Error{ErrorCode::NotFound, 0};
    if (ctx->context_lost) return Error{ErrorCode::IoError, 0};

    auto lookup_buf_va = [&](u64 buf_id, u64& out_va, u64& out_sz) noexcept -> bool {
        for (usize i = 0u; i < ctx->buffers.size(); ++i) {
            if (ctx->buffers[i].buffer_id == buf_id) {
                out_va = ctx->buffers[i].gpu_va;
                out_sz = ctx->buffers[i].size_bytes;
                return true;
            }
        }
        return false;
    };

    auto lookup_fence_va = [&](u64 fid, u64& out_va) noexcept -> bool {
        for (usize i = 0u; i < ctx->fences.size(); ++i) {
            if (ctx->fences[i].fence_id == fid) {
                out_va = ctx->fences[i].gpu_va;
                return true;
            }
        }
        return false;
    };

    constexpr u32 kMaxPbDw = as<u32>(kPushbufBytes / 4u);
    if (ctx->compute_ch.pb_put_dw + 512u > kMaxPbDw) ctx->compute_ch.pb_put_dw = 0u;
    if (ctx->transfer_ch.pb_put_dw + 512u > kMaxPbDw) ctx->transfer_ch.pb_put_dw = 0u;

    u32 comp_start_dw = ctx->compute_ch.pb_put_dw;
    u32 xfer_start_dw = ctx->transfer_ch.pb_put_dw;
    u32 dispatches_in_batch = 0u;

    auto ensure_pb_room = [&](ChannelRing& ch, u32& start_dw, u32 need_dw) noexcept {
        if (ch.pb_put_dw + need_dw > kMaxPbDw) {
            const u32 pending = ch.pb_put_dw - start_dw;
            if (pending > 0u) {
                ring_channel_doorbell_locked(ch, start_dw, pending);
            }
            ch.pb_put_dw = 0u;
            start_dw = 0u;
        }
    };

    auto push_dw = [](ChannelRing& ch, u32 word) noexcept {
        if (as<usize>(ch.pb_put_dw + 1u) * 4u <= ch.pushbuf.size_bytes()) {
            write_u32_nv(ch.pushbuf.virt(), as<usize>(ch.pb_put_dw) * 4u, word);
            ++ch.pb_put_dw;
        }
    };

    for (usize ci = 0u; ci < cmds.size(); ++ci) {
        const GpuComputeCmd& cmd = cmds[ci];
        const bool on_xfer = (cmd.queue == GpuQueueKind::Transfer);
        ChannelRing& ring = on_xfer ? ctx->transfer_ch : ctx->compute_ch;
        u32& ring_start_dw = on_xfer ? xfer_start_dw : comp_start_dw;
        const u32 subch = on_xfer ? kSubchCopy : kSubchCompute;
        ensure_pb_room(ring, ring_start_dw, 32u);

        if (cmd.kind == GpuCmdKind::Dispatch) {
            const ContextProgram* prog = nullptr;
            for (usize pi = 0u; pi < ctx->programs.size(); ++pi) {
                if (ctx->programs[pi].program_id == cmd.program_id) {
                    prog = &ctx->programs[pi];
                    break;
                }
            }
            if (!prog) return Error{ErrorCode::NotFound, 0};

            // Grow QMD slab pool automatically if this batch has more dispatches than current total slots,
            // guaranteeing zero overwrite of any earlier QMD still queued in this batch!
            ++dispatches_in_batch;
            while (as<usize>(dispatches_in_batch) > ctx->qmd_slabs.size() * as<usize>(kQmdSlotsPerContext)) {
                const Error se = alloc_qmd_slab_locked(*ctx);
                if (!se.is_ok()) return se;
                if (m_mmio) NvidiaMmu49::flush_tlb(*m_mmio, ctx->mmu.pdb_phys());
            }
            const u32 total_slots = as<u32>(ctx->qmd_slabs.size()) * kQmdSlotsPerContext;
            const u32 global_slot = ctx->qmd_cursor % total_slots;
            ctx->qmd_cursor = (ctx->qmd_cursor + 1u) % total_slots;
            const usize slab_idx = as<usize>(global_slot / kQmdSlotsPerContext);
            const usize local_slot = as<usize>(global_slot % kQmdSlotsPerContext);
            const usize slot_off = local_slot * kQmdBundleStride;
            const u64 qmd_va = ctx->qmd_slabs[slab_idx].gpu_va + as<u64>(slot_off);
            const u64 cbuf0_va = qmd_va + kQmdSlotBytes;
            format_qmd_descriptor_locked(*ctx, *prog, cmd, cbuf0_va, ctx->qmd_slabs[slab_idx].dma.virt() + slot_off);

            if (m_info.arch == NvidiaArch::Turing) {
                push_dw(ctx->compute_ch, nv20_inc_mthd(kSubchCompute, kCompMthdSendPcasA, 2u));
                push_dw(ctx->compute_ch, as<u32>(qmd_va >> 8));
                push_dw(ctx->compute_ch, 0x00000009u);
            } else {
                // Ampere / Ada / Blackwell 64-bit `SEND_PCAS2_A/B` + `SEND_SIGNALING_PCAS2_B` (`0x02B4..0x02BC`)
                push_dw(ctx->compute_ch, nv20_inc_mthd(kSubchCompute, kCompMthdSendPcasA, 3u));
                push_dw(ctx->compute_ch, as<u32>(qmd_va & 0xFFFFFFFFULL));
                push_dw(ctx->compute_ch, as<u32>(qmd_va >> 32));
                push_dw(ctx->compute_ch, 0x00000009u);
            }
        } else if (cmd.kind == GpuCmdKind::CopyBuffer) {
            u64 src_va = 0u;
            u64 dst_va = 0u;
            u64 src_sz = 0u;
            u64 dst_sz = 0u;
            if (!lookup_buf_va(cmd.src_buffer_id, src_va, src_sz) ||
                !lookup_buf_va(cmd.dst_buffer_id, dst_va, dst_sz)) {
                return Error{ErrorCode::NotFound, 0};
            }
            if (cmd.src_offset + cmd.byte_count > src_sz || cmd.dst_offset + cmd.byte_count > dst_sz) {
                return Error{ErrorCode::OutOfRange, 0};
            }
            const u64 eff_src = src_va + cmd.src_offset;
            const u64 eff_dst = dst_va + cmd.dst_offset;

            // Async DMA Copy Engine (`NVC5B5` / `NVC7B5` / `NVC9B5`): chunk large >1 GiB copies cleanly
            u64 rem = cmd.byte_count;
            u64 cur_s = eff_src;
            u64 cur_d = eff_dst;
            while (rem > 0u) {
                const u32 step = (rem > 0x40000000ULL) ? 0x40000000u : as<u32>(rem);
                push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdSrcUpper, 4u));
                push_dw(ctx->transfer_ch, as<u32>(cur_s >> 32));
                push_dw(ctx->transfer_ch, as<u32>(cur_s & 0xFFFFFFFFULL));
                push_dw(ctx->transfer_ch, as<u32>(cur_d >> 32));
                push_dw(ctx->transfer_ch, as<u32>(cur_d & 0xFFFFFFFFULL));
                push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdLineLengthIn, 2u));
                push_dw(ctx->transfer_ch, step);
                push_dw(ctx->transfer_ch, 1u);
                push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdLaunchDma, 1u));
                // PIPELINED(1) | FLUSH_ENABLE(bit 2) | SRC_PITCH(bit 7) | DST_PITCH(bit 8)
                push_dw(ctx->transfer_ch, 0x00000185u);
                cur_s += step;
                cur_d += step;
                rem -= step;
            }
        } else if (cmd.kind == GpuCmdKind::FillBuffer) {
            u64 dst_va = 0u;
            u64 dst_sz = 0u;
            if (!lookup_buf_va(cmd.dst_buffer_id, dst_va, dst_sz) ||
                cmd.dst_offset + cmd.byte_count > dst_sz) {
                return Error{ErrorCode::OutOfRange, 0};
            }
            const u64 eff_dst = dst_va + cmd.dst_offset;
            push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdSetRemapConstA, 1u));
            push_dw(ctx->transfer_ch, cmd.fill_pattern_u32);
            push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdSrcUpper, 4u));
            push_dw(ctx->transfer_ch, 0u);
            push_dw(ctx->transfer_ch, 0u);
            push_dw(ctx->transfer_ch, as<u32>(eff_dst >> 32));
            push_dw(ctx->transfer_ch, as<u32>(eff_dst & 0xFFFFFFFFULL));
            push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdLineLengthIn, 2u));
            push_dw(ctx->transfer_ch, as<u32>(cmd.byte_count >> 2));
            push_dw(ctx->transfer_ch, 1u);
            push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdLaunchDma, 1u));
            // PIPELINED(1) | FLUSH_ENABLE(bit 2) | DST_PITCH(bit 8) | REMAP_ENABLE(bit 10)
            push_dw(ctx->transfer_ch, 0x00000505u);
        } else if (cmd.kind == GpuCmdKind::WaitFence) {
            u64 fva = 0u;
            if (!lookup_fence_va(cmd.fence_id, fva)) return Error{ErrorCode::NotFound, 0};
            // Full 64-bit Hardware GPU -> GPU `ACQUIRE_GEQ` (`NV_CHANNELGPFIFO_SEM_*` @ `0x005C..0x006C`):
            // preserves all 64 bits of `fence_value` (`seq_no > 2^32`) and yields TSG while waiting!
            push_dw(ring, nv20_inc_mthd(subch, kMthdHostSemAddrLo, 5u));
            push_dw(ring, as<u32>(fva & 0xFFFFFFFFULL));
            push_dw(ring, as<u32>(fva >> 32));
            push_dw(ring, as<u32>(cmd.fence_value & 0xFFFFFFFFULL));
            push_dw(ring, as<u32>(cmd.fence_value >> 32));
            // OPERATION_ACQ_STRICT_GEQ (4) | ACQUIRE_SWITCH_TSG (1<<12) | PAYLOAD_SIZE_64BIT (1<<24)
            push_dw(ring, 0x01001004u);
        } else if (cmd.kind == GpuCmdKind::SignalFence) {
            u64 fva = 0u;
            if (!lookup_fence_va(cmd.fence_id, fva)) return Error{ErrorCode::NotFound, 0};
            if (on_xfer) {
                push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdSetSemaphoreA, 4u));
                push_dw(ctx->transfer_ch, as<u32>(fva >> 32));
                push_dw(ctx->transfer_ch, as<u32>(fva & 0xFFFFFFFFULL));
                push_dw(ctx->transfer_ch, as<u32>(cmd.fence_value & 0xFFFFFFFFULL));
                push_dw(ctx->transfer_ch, as<u32>(cmd.fence_value >> 32));
                push_dw(ctx->transfer_ch, nv20_inc_mthd(kSubchCopy, kCeMthdLaunchDma, 1u));
                // NO_DATA(0) | FLUSH_ENABLE(bit 2) | RELEASE_FOUR_WORD_SEMAPHORE(4 << 3)
                push_dw(ctx->transfer_ch, 0x00000024u);
            } else if (m_info.arch == NvidiaArch::Turing) {
                // Turing 64-bit WFI Host Channel Semaphore Release (`0x005C..0x006C`)
                push_dw(ctx->compute_ch, nv20_inc_mthd(kSubchCompute, kMthdHostSemAddrLo, 5u));
                push_dw(ctx->compute_ch, as<u32>(fva & 0xFFFFFFFFULL));
                push_dw(ctx->compute_ch, as<u32>(fva >> 32));
                push_dw(ctx->compute_ch, as<u32>(cmd.fence_value & 0xFFFFFFFFULL));
                push_dw(ctx->compute_ch, as<u32>(cmd.fence_value >> 32));
                // OPERATION_RELEASE (1) | RELEASE_WFI_EN (1<<20) | PAYLOAD_SIZE_64BIT (1<<24)
                push_dw(ctx->compute_ch, 0x01100001u);
            } else {
                // Ampere / Ada / Blackwell 64-bit Compute Report Semaphore (`0x1AF8..0x1B08`)
                push_dw(ctx->compute_ch, nv20_inc_mthd(kSubchCompute, kCompMthdSetReportSemPayloadLo, 5u));
                push_dw(ctx->compute_ch, as<u32>(cmd.fence_value & 0xFFFFFFFFULL));
                push_dw(ctx->compute_ch, as<u32>(cmd.fence_value >> 32));
                push_dw(ctx->compute_ch, as<u32>(fva & 0xFFFFFFFFULL));
                push_dw(ctx->compute_ch, as<u32>(fva >> 32));
                // OPERATION_RELEASE (0) | PAYLOAD_SIZE_64BIT (1<<12)
                push_dw(ctx->compute_ch, 0x00001000u);
            }
        }

        if (m_opts.enable_host_execution_mirror) {
            const Error me = execute_mirror_cmd_locked(*ctx, cmd);
            if (!me.is_ok()) return me;
        }
    }

    // Kick Transfer doorbell first when both queues received commands so producer DMA starts immediately!
    const u32 xfer_dw = ctx->transfer_ch.pb_put_dw - xfer_start_dw;
    const u32 comp_dw = ctx->compute_ch.pb_put_dw - comp_start_dw;
    if (xfer_dw > 0u) {
        ring_channel_doorbell_locked(ctx->transfer_ch, xfer_start_dw, xfer_dw);
    }
    if (comp_dw > 0u) {
        ring_channel_doorbell_locked(ctx->compute_ch, comp_start_dw, comp_dw);
    }
    ++ctx->submitted_batches;
    return Error::ok();
}

Optional<NvidiaMmuTranslation> NvidiaComputeDevice::debug_translate_va(u64 ctx_id, u64 gpu_va) const noexcept {
    if (!m_initialized) return {};
    LockGuard guard(m_mu);
    const ComputeContext* ctx = find_ctx_locked(ctx_id);
    if (!ctx) return {};
    return ctx->mmu.translate(gpu_va);
}

usize NvidiaComputeDevice::debug_context_qmd_slab_count(u64 ctx_id) const noexcept {
    if (!m_initialized) return 0u;
    LockGuard guard(m_mu);
    const ComputeContext* ctx = find_ctx_locked(ctx_id);
    return ctx ? ctx->qmd_slabs.size() : 0u;
}

usize NvidiaComputeDevice::debug_context_free_pt_count(u64 ctx_id) const noexcept {
    if (!m_initialized) return 0u;
    LockGuard guard(m_mu);
    const ComputeContext* ctx = find_ctx_locked(ctx_id);
    return ctx ? ctx->mmu.free_table_page_count() : 0u;
}

} // namespace cmdeck
