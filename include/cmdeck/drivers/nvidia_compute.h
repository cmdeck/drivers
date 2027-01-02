#pragma once
#include "cmdeck/abi/prelude.h"

#include "cmdeck/drivers/nvidia_display.h"
#include "cmdeck/kernel/dma.h"
#include "cmdeck/kernel/gpu_compute_hal.h"
#include "cmdeck/kernel/gpu_hal.h"
#include "cmdeck/kernel/gpu_ir.h"
#include "cmdeck/kernel/page_alloc.h"
#include "cmdeck/kernel/pcie.h"
#include "keel/array.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/optional.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/smart_ptr.h"
#include "keel/static_array.h"
#include "keel/string.h"
#include "keel/sync.h"

namespace cmdeck {

/// Physical memory aperture targeted by an NVIDIA GV100+ (`MMU_VER2`) PDE/PTE.
enum class NvidiaMmuAperture : u8 {
    Invalid = 0,
    VidMem = 1,
    SysMemCoherent = 2,
    SysMemNonCoherent = 3,
};

struct NvidiaMmuTranslation {
    u64 phys_addr = 0u;
    NvidiaMmuAperture aperture = NvidiaMmuAperture::Invalid;
    bool is_huge_2m = false;
    bool writable = false;
    bool privileged = false;
};

/// 49-bit 5-level Per-Context NVIDIA GPU Virtual Memory Manager (`GV100` / `Turing` / `Ampere` / `Ada` / `Blackwell`):
/// `PDE3 (bits 48:47) -> PDE2 (46:38) -> PDE1 (37:29) -> Dual-PDE0 (28:21, 2 MiB Huge PTE or PT ptr) -> PTE4K (20:12)`.
/// Enforces strictly Non-Privileged (`PRIVILEGE = 0`) user mappings for multi-process isolation.
class NvidiaMmu49 {
public:
    static constexpr u64 kVaLimitBytes = 1ULL << 49;
    static constexpr u64 kPageSize4K = 4096ULL;
    static constexpr u64 kPageSize2M = 2ULL * 1024ULL * 1024ULL;

    NvidiaMmu49() noexcept = default;
    ~NvidiaMmu49() noexcept { shutdown(); }

    NvidiaMmu49(const NvidiaMmu49&) = delete;
    NvidiaMmu49& operator=(const NvidiaMmu49&) = delete;

    [[nodiscard]] Error init(PageBitmapAllocator& pages) noexcept;
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return m_pages != nullptr && m_pdb_phys != 0u; }
    [[nodiscard]] u64 pdb_phys() const noexcept { return m_pdb_phys; }
    [[nodiscard]] usize allocated_table_pages() const noexcept { return m_tables.size(); }

    /// Allocates a non-overlapping virtual address range (reusing freed spans before bumping `m_next_va`).
    [[nodiscard]] u64 alloc_va_range(u64 size_bytes, u64 alignment = kPageSize4K) noexcept;
    /// Frees and recycles a virtual address span back into the context's coalescing VA free-list.
    void free_va_range(u64 gpu_va, u64 size_bytes) noexcept;
    [[nodiscard]] usize free_table_page_count() const noexcept { return m_free_tables.size(); }
    [[nodiscard]] usize free_va_span_count() const noexcept { return m_free_va_spans.size(); }

    /// Maps physically contiguous 2 MiB Huge Pages directly into `Dual-PDE0` (`IS_PTE = 1`).
    [[nodiscard]] Error map_huge_2m(u64 gpu_va,
                                    u64 phys_addr,
                                    usize count_2m,
                                    NvidiaMmuAperture aperture,
                                    bool writable = true) noexcept;

    /// Maps 4 KiB pages into `PTE4K` leaves under `Dual-PDE0` QWORD1.
    [[nodiscard]] Error map_pages_4k(u64 gpu_va,
                                     u64 phys_addr,
                                     usize count_4k,
                                     NvidiaMmuAperture aperture,
                                     bool writable = true) noexcept;

    /// Smart mapper: uses 2 MiB Huge PTEs for aligned 2 MiB spans and 4 KiB PTEs for heads/tails.
    [[nodiscard]] Error map_range(u64 gpu_va,
                                  u64 phys_addr,
                                  u64 size_bytes,
                                  NvidiaMmuAperture aperture,
                                  bool writable = true) noexcept;

    void unmap_range(u64 gpu_va, u64 size_bytes) noexcept;

    [[nodiscard]] Optional<NvidiaMmuTranslation> translate(u64 gpu_va) const noexcept;

    /// Formats a 4 KiB `NV_RAMIN` Instance Block binding this 49-bit `PDB` (`USE_VER2_PT_FORMAT`),
    /// `USERD` control block, and `GPFIFO` ring base/length.
    void format_ramin_instance_block(MutByteRef inst_4k,
                                     u64 userd_phys,
                                     u64 gpfifo_gpu_va,
                                     u32 gpfifo_entries_pow2) const noexcept;

    /// Issues a hardware GPU MMU TLB invalidation for this `PDB` (`0x100CB8` / `0x100CBC`).
    static void flush_tlb(GpuMmioIo& bar0, u64 pdb_phys) noexcept;

private:
    [[nodiscard]] u8* alloc_table_page(u64& out_phys) noexcept;
    [[nodiscard]] u8* phys_to_virt(u64 phys) const noexcept;
    [[nodiscard]] u8* ensure_pde_child(u64* parent_table, usize index) noexcept;
    [[nodiscard]] u64* ensure_pte4k_table(u8* pde0_bytes, usize pde0_index) noexcept;

    struct VaSpan {
        u64 base = 0u;
        u64 size = 0u;
    };

    PageBitmapAllocator* m_pages = nullptr;
    u64 m_pdb_phys = 0u;
    u8* m_pdb_virt = nullptr;
    u64 m_next_va = 0x0000000100000000ULL; // Start user VA allocations at +4 GiB
    Array<DmaBuffer> m_tables{};
    Array<u64> m_free_tables{};
    Array<VaSpan> m_free_va_spans{};
};

/// Physical VRAM region allocator with 2 MiB Huge Page granularity, display & GSP WPR2 carveouts,
/// and reference-counted blocks for zero-copy cross-process `GpuBufferExport/Import`.
class NvidiaVramAllocator {
public:
    static constexpr u64 kChunkSize = 4096ULL;
    static constexpr u64 kHugeSize = 2ULL * 1024ULL * 1024ULL;

    NvidiaVramAllocator() noexcept = default;

    [[nodiscard]] Error init(u64 total_vram_bytes,
                             u64 reserved_low_display_bytes,
                             u64 reserved_high_gsp_bytes) noexcept;
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return m_usable_bytes > 0u; }
    [[nodiscard]] u64 total_bytes() const noexcept { return m_total_bytes; }
    [[nodiscard]] u64 reserved_display_bytes() const noexcept { return m_reserved_low; }
    [[nodiscard]] u64 reserved_gsp_bytes() const noexcept { return m_reserved_high; }
    [[nodiscard]] u64 usable_bytes() const noexcept { return m_usable_bytes; }
    [[nodiscard]] u64 free_bytes() const noexcept;

    /// Allocates a physical VRAM range (`prefer_2m = true` aligns to 2 MiB) and sets `ref_count = 1`.
    [[nodiscard]] Result<u64> alloc_block(u64 size_bytes, bool prefer_2m, u64& out_phys_offset) noexcept;
    [[nodiscard]] Error retain_block(u64 block_handle) noexcept;
    [[nodiscard]] Error release_block(u64 block_handle) noexcept;
    [[nodiscard]] Optional<u64> block_phys_offset(u64 block_handle) const noexcept;
    [[nodiscard]] Optional<u64> block_size_bytes(u64 block_handle) const noexcept;
    [[nodiscard]] u32 block_ref_count(u64 block_handle) const noexcept;

private:
    struct VramBlock {
        u64 handle = 0u;
        u64 offset = 0u;
        u64 size = 0u;
        u32 ref_count = 0u;
        bool free = true;
    };

    u64 m_total_bytes = 0u;
    u64 m_reserved_low = 0u;
    u64 m_reserved_high = 0u;
    u64 m_pool_base = 0u;
    u64 m_usable_bytes = 0u;
    u64 m_used_bytes = 0u;
    u64 m_next_handle = 1u;
    Array<VramBlock> m_blocks{};
};

/// 3-level Radix3 non-contiguous DMA page table used by NVIDIA `GSP-RM` to map multi-megabyte
/// RISC-V firmware images out of 4 KiB `PageBitmapAllocator` pages.
class NvidiaGspRadix3 {
public:
    NvidiaGspRadix3() noexcept = default;
    ~NvidiaGspRadix3() noexcept { reset(); }

    NvidiaGspRadix3(const NvidiaGspRadix3&) = delete;
    NvidiaGspRadix3& operator=(const NvidiaGspRadix3&) = delete;

    [[nodiscard]] Error build(PageBitmapAllocator& pages, ByteRef firmware_image) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool is_valid() const noexcept { return m_root.is_valid() && m_image_size > 0u; }
    [[nodiscard]] u64 root_phys() const noexcept { return m_root.phys(); }
    [[nodiscard]] usize image_size() const noexcept { return m_image_size; }
    [[nodiscard]] usize leaf_page_count() const noexcept { return m_data_pages.size(); }

private:
    DmaBuffer m_root{};
    Array<DmaBuffer> m_l1_pages{};
    Array<DmaBuffer> m_l2_pages{};
    Array<DmaBuffer> m_data_pages{};
    usize m_image_size = 0u;
};

/// Open-protocol NVIDIA `GSP-RM` RISC-V firmware loader & `'VRPC'` message queue client
/// (`Turing` / `Ampere` / `Ada` / `Blackwell`).
class NvidiaGspClient {
public:
    static constexpr u32 kVrpcMagic = 0x43505256u; // 'VRPC'
    static constexpr u64 kWprMetaMagic = 0x5DC341B6E70925A7ULL;

    // Open GSP-RM RPC function IDs
    static constexpr u32 kRpcSetSystemInfo = 0x0015u;
    static constexpr u32 kRpcSetRegistry = 0x0016u;
    static constexpr u32 kRpcAllocRootClient = 0x0021u;
    static constexpr u32 kRpcAllocDevice = 0x0022u;
    static constexpr u32 kRpcAllocCtxTsg = 0x0023u;
    static constexpr u32 kRpcAllocChannelDma = 0x0024u;
    static constexpr u32 kRpcFreeObject = 0x0025u;
    static constexpr u32 kRpcResetTsg = 0x0041u;
    static constexpr u32 kEventGspInitDone = 0x1002u;

    NvidiaGspClient() noexcept = default;
    ~NvidiaGspClient() noexcept { shutdown(); }

    NvidiaGspClient(const NvidiaGspClient&) = delete;
    NvidiaGspClient& operator=(const NvidiaGspClient&) = delete;

    [[nodiscard]] Error init(PageBitmapAllocator& pages,
                             GpuMmioIo& bar0,
                             const NvidiaChipInfo& chip,
                             u64 total_vram_bytes,
                             bool preserve_display_scanout,
                             ByteRef gsp_firmware_blob,
                             bool allow_simulated_when_no_fw = false,
                             ByteRef booter_load_blob = {}) noexcept;
    void shutdown() noexcept;

    [[nodiscard]] bool is_ready() const noexcept { return m_ready; }
    [[nodiscard]] bool is_hardware_gsp_booted() const noexcept { return m_hw_booted; }
    [[nodiscard]] bool is_sec2_booter_executed() const noexcept { return m_sec2_executed; }
    [[nodiscard]] u64 wpr2_reserved_bytes() const noexcept { return m_wpr2_bytes; }
    [[nodiscard]] u64 cmd_ring_phys() const noexcept { return m_cmd_ring.phys(); }
    [[nodiscard]] u64 status_ring_phys() const noexcept { return m_stat_ring.phys(); }
    [[nodiscard]] u64 wpr_meta_phys() const noexcept { return m_wpr_meta.phys(); }
    [[nodiscard]] u32 rpc_sent_count() const noexcept { return m_rpc_seq; }

    [[nodiscard]] Result<u32> rpc_alloc_tsg(u64 pdb_phys,
                                            GpuContextPriority priority,
                                            u32& out_work_submit_token_compute,
                                            u32& out_work_submit_token_copy) noexcept;
    [[nodiscard]] Error rpc_bind_channel(u32 tsg_handle,
                                         u16 engine_class,
                                         u64 inst_block_phys,
                                         u64 userd_phys,
                                         u32 work_submit_token) noexcept;
    [[nodiscard]] Error rpc_reset_tsg(u32 tsg_handle) noexcept;
    [[nodiscard]] Error rpc_free_tsg(u32 tsg_handle) noexcept;

private:
    [[nodiscard]] Error execute_sec2_booter_load(PageBitmapAllocator& pages,
                                                 GpuMmioIo& bar0,
                                                 ByteRef booter_blob,
                                                 u64 wpr_meta_phys,
                                                 u64 wpr_start,
                                                 u64 wpr_end) noexcept;
    [[nodiscard]] Error send_rpc(u32 function_id, ByteRef payload) noexcept;

    GpuMmioIo* m_mmio = nullptr;
    NvidiaChipInfo m_chip{};
    NvidiaGspRadix3 m_radix3{};
    DmaBuffer m_wpr_meta{};  // 4 KiB GspFwWprMeta
    DmaBuffer m_cmd_ring{};  // 64 KiB CPU -> GSP MsgQueue
    DmaBuffer m_stat_ring{}; // 64 KiB GSP -> CPU MsgQueue
    u64 m_wpr2_bytes = 0u;
    u32 m_cmd_write_idx = 0u;
    u32 m_rpc_seq = 0u;
    u32 m_root_client_h = 0xC1000001u;
    u32 m_next_tsg_h = 0x75600001u;
    u32 m_next_token = 0x100u;
    bool m_hw_booted = false;
    bool m_sec2_executed = false;
    bool m_simulated = false;
    bool m_ready = false;
};

/// Compiled 128-bit NVIDIA SASS compute kernel (`SM75` Turing / `SM86` Ampere / `SM89` Ada / `SM120` Blackwell).
struct NvidiaSassKernel {
    u32 sm_version = 75u;
    Array<u8> code{};          // Multiple of 16 bytes (128-bit SASS instructions)
    u32 gpr_count = 16u;       // R0..R(gpr_count-1); R255 = RZ
    u32 barrier_count = 0u;    // 0 or 1 (BAR.SYNC 0)
    u32 workgroup_size[3]{1u, 1u, 1u};
    u32 shared_mem_bytes = 0u;
    bool uses_fp64 = false;
    bool uses_dp4a = false;
    bool uses_shared_mem = false;
};

struct NvidiaSassValidationSummary {
    u32 instruction_count = 0u;
    u32 global_mem_count = 0u;
    u32 shared_mem_count = 0u;
    u32 fp64_alu_count = 0u;
    u32 dp4a_count = 0u;
    u32 shuffle_count = 0u;
    u32 barrier_sync_count = 0u;
    u32 scoreboard_wait_count = 0u;
    u32 carry_hi_add_count = 0u;
    bool has_exit = false;
    bool has_bra_self_padding = false;
    bool control_words_valid = false;
};

/// Translates `KeelGpuIr::Compute` into 128-bit NVIDIA SASS machine code (`SM75` / `SM86` / `SM89` / `SM120`)
/// with hardware scoreboard barrier tracking.
[[nodiscard]] Result<NvidiaSassKernel> compile_nvidia_sass_compute(const GpuIrModule& ir,
                                                                   u32 sm_version) noexcept;

/// Builds a specialized `NativeIsa` 128-bit SASS fast-path kernel (`SgemmTiled`, `DgemmTiled`,
/// `CgemmTiled`, `FftRadixStockham`, `Q8GemvDp4a`) for `SM75..SM120`.
[[nodiscard]] Result<NvidiaSassKernel> build_nvidia_native_builtin_sass(NativeKernelBuiltin builtin,
                                                                        u32 sm_version) noexcept;

/// Decodes and validates a 128-bit NVIDIA SASS kernel binary (alignment, opcodes, scoreboard barriers, `EXIT`).
[[nodiscard]] Result<NvidiaSassValidationSummary> validate_nvidia_sass_kernel(const NvidiaSassKernel& kernel) noexcept;

struct NvidiaComputeInitOptions {
    u64 reserved_display_bytes = 0u;
    bool shares_engine_with_ui = false;
    bool rebar_full_vram = false;
    ByteRef gsp_firmware_blob{};
    ByteRef booter_load_blob{};
    /// Enables deterministic host / pre-GSP software execution of submitted command batches
    /// alongside full hardware MMU, GPFIFO, QMD, Copy Engine, and Doorbell ring generation.
    bool enable_host_execution_mirror = false;
    bool allow_simulated_gsp = false;
};

/// Binary-safe `CMDECK_ABI` service descriptor registered under `"gpu.compute.nvidia.ctl"`
/// so dynamically loaded `/data/drivers/nvidia_compute.drv` triggers late firmware & PCI binding.
struct CmdeckNvidiaComputeCtlService {
    u32 abi_version = 1u;
    u32 struct_size = as<u32>(sizeof(CmdeckNvidiaComputeCtlService));
    i32 (CMDECK_ABI *rescan_and_bind)(const CmdeckKernelApi* api) noexcept = nullptr;
    u32 (CMDECK_ABI *active_adapter_count)() noexcept = nullptr;
};

/// Multi-Process NVIDIA Compute & Async DMA Driver (`Turing`, `Ampere`, `Ada`, `Blackwell`):
/// - Per-context 49-bit `NvidiaMmu49` (`PDB`) & non-privileged `GPFIFO` command rings
/// - Dual hardware queues per context: `Compute` (`QMD v2/v3/v4`) + `Transfer` (`Copy Engine`)
/// - 64-bit memory `TimelineFence`, `2 MiB` Huge Pages, `Pinned Shm` import, Cross-Process VRAM Share
/// - Cooperative `Reclaimable` VRAM eviction, Per-Context `TSG` TDR reset, & `CMDECK_ABI` ops export.
class NvidiaComputeDevice {
public:
    static constexpr u32 kGpFifoEntries = 512u; // Power of 2
    static constexpr usize kPushbufBytes = 65536u;
    static constexpr usize kQmdSlotBytes = 256u;
    static constexpr usize kConstBufSlotBytes = 512u;

    NvidiaComputeDevice() noexcept = default;
    ~NvidiaComputeDevice() noexcept { shutdown(); }

    NvidiaComputeDevice(const NvidiaComputeDevice&) = delete;
    NvidiaComputeDevice& operator=(const NvidiaComputeDevice&) = delete;

    [[nodiscard]] Error init_pci(PageBitmapAllocator& pages,
                                 PcieBus& bus,
                                 const PcieDeviceInfo& dev,
                                 const NvidiaComputeInitOptions& opts = {}) noexcept;

    [[nodiscard]] Error init_mmio(PageBitmapAllocator& pages,
                                  GpuMmioIo& bar0,
                                  MutByteRef bar1_aper,
                                  u64 bar1_phys_base,
                                  u16 device_id,
                                  const NvidiaComputeInitOptions& opts = {}) noexcept;

    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
    [[nodiscard]] const NvidiaChipInfo& chip_info() const noexcept { return m_info; }
    [[nodiscard]] const NvidiaGspClient& gsp_client() const noexcept { return m_gsp; }
    [[nodiscard]] u32 doorbell_kick_count() const noexcept { return m_doorbell_kicks; }
    [[nodiscard]] u32 last_doorbell_token() const noexcept { return m_last_doorbell_token; }
    [[nodiscard]] bool native_self_test_passed() const noexcept { return m_native_isa_verified; }
    [[nodiscard]] usize debug_context_qmd_slab_count(u64 ctx_id) const noexcept;
    [[nodiscard]] usize debug_context_free_pt_count(u64 ctx_id) const noexcept;

    /// Returns the binary-safe `CMDECK_ABI` POD operations table for `GpuComputeRegistry` / `*.drv`.
    [[nodiscard]] CmdeckGpuComputeOps make_abi_ops() noexcept;

    // Direct C++ methods (1:1 backing for `CmdeckGpuComputeOps`)
    [[nodiscard]] Error query_caps(GpuComputeCaps& out_caps) const noexcept;
    [[nodiscard]] Result<u64> create_context(const GpuContextCreateDesc& desc) noexcept;
    [[nodiscard]] Error destroy_context(u64 ctx_id) noexcept;
    [[nodiscard]] Error reset_context_tdr(u64 ctx_id) noexcept;
    [[nodiscard]] Result<GpuContextStats> query_context_stats(u64 ctx_id) const noexcept;

    [[nodiscard]] Result<GpuBufferInfo> alloc_buffer(u64 ctx_id, u64 size_bytes, u32 flags) noexcept;
    [[nodiscard]] Result<GpuBufferInfo> import_host_memory(u64 ctx_id,
                                                           u64 host_phys,
                                                           void* host_virt,
                                                           u64 size_bytes,
                                                           u32 flags) noexcept;
    [[nodiscard]] Error free_buffer(u64 ctx_id, u64 buffer_id) noexcept;
    [[nodiscard]] Result<GpuSharedBufferToken> export_buffer(u64 ctx_id, u64 buffer_id) noexcept;
    [[nodiscard]] Result<GpuBufferInfo> import_shared_buffer(u64 target_ctx_id,
                                                             u64 export_token,
                                                             u32 flags) noexcept;
    [[nodiscard]] Error release_export_token(u64 export_token) noexcept;
    [[nodiscard]] Result<u64> reclaim_cache(u64 target_bytes) noexcept;

    [[nodiscard]] Result<u64> create_program(u64 ctx_id, const GpuProgramCreateDesc& desc) noexcept;
    [[nodiscard]] Error destroy_program(u64 ctx_id, u64 program_id) noexcept;

    [[nodiscard]] Result<GpuFenceInfo> create_fence(u64 ctx_id, u64 initial_value) noexcept;
    [[nodiscard]] Error destroy_fence(u64 ctx_id, u64 fence_id) noexcept;
    [[nodiscard]] Result<u64> read_fence(u64 ctx_id, u64 fence_id) const noexcept;
    [[nodiscard]] Error wait_fence(u64 ctx_id, u64 fence_id, u64 target_value, u64 timeout_ns) noexcept;
    [[nodiscard]] Error submit_batch(u64 ctx_id, ArrayRef<GpuComputeCmd> cmds) noexcept;

    /// Inspects a context's underlying 49-bit GPU MMU translation (for verification & diagnostics).
    [[nodiscard]] Optional<NvidiaMmuTranslation> debug_translate_va(u64 ctx_id, u64 gpu_va) const noexcept;

private:
    struct BackingMem {
        u64 backing_id = 0u;
        bool is_vram = false;
        u64 vram_block_handle = 0u;
        u64 phys_addr = 0u;
        u64 size_bytes = 0u;
        u8* host_shadow_ptr = nullptr;
        Array<u8> mirror_bytes{}; // Used only when `enable_host_execution_mirror` && BAR1 doesn't cover offset
        u32 pin_count = 1u;
    };

    struct ExportEntry {
        u64 export_token = 0u;
        u64 backing_id = 0u;
        u64 size_bytes = 0u;
        bool active = false;
    };

    struct ContextBuffer {
        u64 buffer_id = 0u;
        u64 backing_id = 0u;
        u64 gpu_va = 0u;
        u64 mapped_bytes = 0u;
        u64 size_bytes = 0u;
        u32 page_granularity = 4096u;
        u32 flags = 0u;
        u8* host_ptr = nullptr;
    };

    struct ContextProgram {
        u64 program_id = 0u;
        ComputeProgramFormat format = ComputeProgramFormat::KeelIr;
        NativeKernelBuiltin builtin = NativeKernelBuiltin::None;
        NvidiaSassKernel sass{};
        GpuIrModule ir_copy{};
        bool has_ir = false;
        u64 code_gpu_va = 0u;
        DmaBuffer code_dma{};
        u32 dynamic_smem_bytes = 0u;
    };

    struct ContextFence {
        u64 fence_id = 0u;
        u64 gpu_va = 0u;
        u32 slot_index = 0u;
    };

    struct ChannelRing {
        u16 engine_class = 0u;
        u32 work_submit_token = 0u;
        DmaBuffer inst_block{}; // 4 KiB NV_RAMIN
        DmaBuffer userd{};      // 4 KiB NV_USERD (GP_GET @ 0x88, GP_PUT @ 0x8C)
        DmaBuffer gpfifo{};     // 4 KiB (512 x 8-byte non-privileged GPFIFO entries)
        DmaBuffer pushbuf{};    // 64 KiB pushbuffer
        u64 gpfifo_gpu_va = 0u;
        u64 pushbuf_gpu_va = 0u;
        u32 gp_put = 0u;
        u32 pb_put_dw = 0u;
    };

    struct QmdSlab {
        DmaBuffer dma{};
        u64 gpu_va = 0u;
    };

    struct ComputeContext {
        u64 ctx_id = 0u;
        GpuContextCreateDesc desc{};
        u32 tsg_handle = 0u;
        NvidiaMmu49 mmu{};
        ChannelRing compute_ch{};
        ChannelRing transfer_ch{};
        Array<QmdSlab> qmd_slabs{}; // Dynamically growable 64 KiB slabs (64 x 1 KiB QMD+c[0] bundles each)
        u32 qmd_cursor = 0u;
        DmaBuffer fence_page{}; // 4 KiB coherent page (up to 512 x 64-bit timeline fences)
        u64 fence_page_gpu_va = 0u;
        Array<bool> fence_slot_used{};
        Array<ContextBuffer> buffers{};
        Array<ContextProgram> programs{};
        Array<ContextFence> fences{};
        u64 active_vram_bytes = 0u;
        u64 reclaimable_vram_bytes = 0u;
        u64 submitted_batches = 0u;
        u32 tdr_resets = 0u;
        bool context_lost = false;
        bool vram_pressure_pending = false;
    };

    [[nodiscard]] ComputeContext* find_ctx_locked(u64 ctx_id) noexcept;
    [[nodiscard]] const ComputeContext* find_ctx_locked(u64 ctx_id) const noexcept;
    [[nodiscard]] BackingMem* find_backing_locked(u64 backing_id) noexcept;
    [[nodiscard]] u8* resolve_backing_bytes_locked(BackingMem& bm) noexcept;
    [[nodiscard]] Error alloc_qmd_slab_locked(ComputeContext& ctx) noexcept;
    [[nodiscard]] Error init_channel_ring_locked(ComputeContext& ctx,
                                                 ChannelRing& ch,
                                                 u16 engine_class,
                                                 u32 submit_token) noexcept;
    void ring_channel_doorbell_locked(ChannelRing& ch, u32 seg_start_dw, u32 seg_count_dw) noexcept;
    void format_qmd_descriptor_locked(const ComputeContext& ctx,
                                      const ContextProgram& prog,
                                      const GpuComputeCmd& cmd,
                                      u64 cbuf0_gpu_va,
                                      u8* qmd_256b) const noexcept;
    [[nodiscard]] Error execute_mirror_cmd_locked(ComputeContext& ctx, const GpuComputeCmd& cmd) noexcept;
    [[nodiscard]] bool run_startup_native_self_check() noexcept;
    void release_backing_locked(u64 backing_id) noexcept;

    PageBitmapAllocator* m_pages = nullptr;
    GpuMmioIo* m_mmio = nullptr;
    LiveMmioIo m_live_mmio{};
    u8* m_mapped_bar0 = nullptr;
    usize m_mapped_bar0_bytes = 0u;
    u8* m_mapped_bar1 = nullptr;
    usize m_mapped_bar1_bytes = 0u;
    MutByteRef m_bar1_aper{};
    u64 m_bar1_phys_base = 0u;

    NvidiaChipInfo m_info{};
    u16 m_device_id = 0u;
    NvidiaComputeInitOptions m_opts{};
    NvidiaVramAllocator m_vram{};
    NvidiaGspClient m_gsp{};

    mutable Mutex m_mu{};
    Array<UniquePtr<ComputeContext>> m_contexts{};
    Array<BackingMem> m_backings{};
    Array<ExportEntry> m_exports{};
    u64 m_next_ctx_id = 1u;
    u64 m_next_buf_id = 1u;
    u64 m_next_prog_id = 1u;
    u64 m_next_fence_id = 1u;
    u64 m_next_backing_id = 1u;
    u64 m_next_export_token = 0x5348520000000001ULL;
    u32 m_doorbell_kicks = 0u;
    u32 m_last_doorbell_token = 0u;
    bool m_native_isa_verified = false;
    bool m_initialized = false;
};

} // namespace cmdeck
