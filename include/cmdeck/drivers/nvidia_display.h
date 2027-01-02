#pragma once
#include "cmdeck/abi/prelude.h"

#include "cmdeck/kernel/dma.h"
#include "cmdeck/kernel/framebuffer.h"
#include "cmdeck/kernel/gpu_hal.h"
#include "cmdeck/kernel/page_alloc.h"
#include "cmdeck/kernel/pcie.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/optional.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/string.h"
#include "keel/sync.h"

namespace cmdeck {

inline constexpr u16 kNvidiaPciVendorId = 0x10DEu;

enum class NvidiaArch : u8 {
    Unknown = 0,
    Turing = 1,    // TU102/TU104/TU106/TU116/TU117 (SM75, NVDisplay v4.0, C57D/C5C0/C5B5)
    Ampere = 2,    // GA102/GA103/GA104/GA106/GA107 (SM86, NVDisplay v4.1, C67D/C7C0/C7B5)
    Ada = 3,       // AD102/AD103/AD104/AD106/AD107 (SM89, NVDisplay v4.2, C77D/C9C0/C7B5)
    Blackwell = 4, // GB202/GB203/GB205/GB206/GB207 (SM120, NVDisplay v5.0, C87D/CBC0/C9B5)
};

struct NvidiaChipInfo {
    NvidiaArch arch = NvidiaArch::Unknown;
    u16 chipset = 0u;       // NV_PMC_BOOT_0[28:20] or NV_PMC_BOOT_42[29:20] (0x166=TU106..0x1B3=GB203)
    u8 revision = 0u;       // Silicon revision
    u16 core_class = 0u;    // 0xC57D (Turing), 0xC67D (Ampere), 0xC77D (Ada), 0xC87D (Blackwell)
    u16 window_class = 0u;  // 0xC57E (Turing), 0xC67E (Ampere/Ada), 0xC87E (Blackwell)
    u16 cursor_class = 0u;  // 0xC57A (Turing), 0xC67A (Ampere/Ada), 0xC87A (Blackwell)
    u16 compute_class = 0u; // 0xC5C0 (Turing), 0xC7C0 (Ampere), 0xC9C0 (Ada), 0xCBC0 (Blackwell)
    u16 copy_class = 0u;    // 0xC5B5 (Turing), 0xC7B5 (Ampere/Ada), 0xC9B5 (Blackwell)
    u32 sm_version = 0u;    // 75 (Turing), 86 (Ampere), 89 (Ada), 120 (Blackwell GB20x)
    u32 default_sms = 0u;   // Nominal SM count for the die family
    u32 max_optin_smem_bytes = 65536u; // Max dynamic shared memory per workgroup
    bool needs_gsp_for_3d = true;
    StringRef firmware_dir{};
    StringRef name{};
};

/// Decodes `NV_PMC_BOOT_0` (`BAR0 + 0x000000`) for Turing, Ampere, and Ada dies.
[[nodiscard]] Optional<NvidiaChipInfo> parse_nvidia_pmc_boot0(u32 boot0) noexcept;

/// Decodes `NV_PMC_BOOT_0` (`0x000000`) + `NV_PMC_BOOT_42` (`0x000A00`) across Turing, Ampere, Ada, and Blackwell.
[[nodiscard]] Optional<NvidiaChipInfo> parse_nvidia_pmc_boot(u32 boot0, u32 boot42) noexcept;

/// Classifies display- and compute-capable NVIDIA GeForce / RTX / Workstation GPUs (GTX 16, RTX 20/30/40/50).
[[nodiscard]] Optional<NvidiaChipInfo> classify_nvidia_gpu_pci_id(u16 vendor_id,
                                                                  u16 device_id) noexcept;

/// Queries total physical VRAM size in bytes from `BAR0` (`0x100CE0` on Turing, `0x1183A4` on Ampere/Ada/Blackwell).
[[nodiscard]] u64 query_nvidia_vram_bytes(const GpuMmioIo& bar0, NvidiaArch arch) noexcept;

struct NvidiaDisplayInitOptions {
    u32 pref_width = 1280u;
    u32 pref_height = 800u;
    u32 pref_pitch_bytes = 0u;
    u32 pref_dpi = 0u;
    u64 boot_fb_phys = 0u;
    u32 scanout_buffers = 2u; // 2 or 3 linear scanout buffers
    bool require_active_head = false;
};

/// Bare-metal NVIDIA `NVDisplay` (Turing / Ampere / Ada) `DisplayDriver`:
/// UEFI GOP pipe/SOR takeover, RAMHT + Context DMA ISO binding, atomic VSync Window DMA page-flip,
/// and 64x64 ARGB8888 hardware cursor over the Cursor PIO channel.
class NvidiaDisplayDevice final : public DisplayDriver {
public:
    static constexpr u32 kMaxScanouts = 3u;
    static constexpr u32 kCursorSize = 64u;
    static constexpr u32 kCoreIsoDmaHandle = 0xD1500001u;
    static constexpr u32 kWindowIsoDmaHandle = 0xD1500002u;

    NvidiaDisplayDevice() noexcept = default;
    ~NvidiaDisplayDevice() noexcept override { shutdown(); }

    NvidiaDisplayDevice(const NvidiaDisplayDevice&) = delete;
    NvidiaDisplayDevice& operator=(const NvidiaDisplayDevice&) = delete;

    [[nodiscard]] Error init_pci(PageBitmapAllocator& pages,
                                 PcieBus& bus,
                                 const PcieDeviceInfo& dev,
                                 const NvidiaDisplayInitOptions& opts = {}) noexcept;

    [[nodiscard]] Error init_mmio(PageBitmapAllocator& pages,
                                  GpuMmioIo& bar0,
                                  MutByteRef visible_vram,
                                  u64 vram_phys_base,
                                  u16 device_id,
                                  const NvidiaDisplayInitOptions& opts = {}) noexcept;

    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
    [[nodiscard]] const NvidiaChipInfo& chip_info() const noexcept { return m_info; }
    [[nodiscard]] u32 active_head() const noexcept { return m_head; }
    [[nodiscard]] u32 active_window() const noexcept { return m_window; }
    [[nodiscard]] u32 active_sor() const noexcept { return m_sor; }
    [[nodiscard]] u64 vram_total_bytes() const noexcept { return m_vram_total_bytes; }
    [[nodiscard]] bool using_vram_iso() const noexcept { return m_using_vram_iso; }
    [[nodiscard]] bool bar1_virtual_vmm_detected() const noexcept { return m_bar1_virtual_vmm; }
    [[nodiscard]] u32 channel_exception_count() const noexcept { return m_chan_exceptions; }
    [[nodiscard]] u64 inst_mem_phys() const noexcept { return m_inst_dma.phys(); }

    [[nodiscard]] u32 scanout_count() const noexcept override { return m_scanout_count; }
    [[nodiscard]] u32 active_scanout_index() const noexcept override { return m_active_buf; }
    [[nodiscard]] u32 back_scanout_index() const noexcept override {
        return (m_scanout_count > 1u) ? ((m_active_buf + 1u) % m_scanout_count) : 0u;
    }
    [[nodiscard]] MutByteRef scanout_bytes(u32 buffer_index) noexcept override {
        return (buffer_index < m_scanout_count) ? m_scanout_ref[buffer_index] : MutByteRef{};
    }
    [[nodiscard]] ByteRef scanout_bytes(u32 buffer_index) const noexcept override {
        if (buffer_index >= m_scanout_count) return {};
        const auto& r = m_scanout_ref[buffer_index];
        return ByteRef(r.data(), r.size());
    }
    [[nodiscard]] u64 scanout_phys(u32 idx) const noexcept {
        return (idx < m_scanout_count) ? m_scanout_phys[idx] : 0u;
    }
    [[nodiscard]] u64 scanout_gpu_addr(u32 idx) const noexcept {
        return (idx < m_scanout_count) ? m_scanout_gpu_addr[idx] : 0u;
    }

    [[nodiscard]] Error flip_scanout(u32 buffer_index, bool wait_vsync = true) noexcept override;
    [[nodiscard]] Error flip_next_buffer(bool wait_vsync = true) noexcept;

    // DisplayDriver HAL overrides
    [[nodiscard]] GpuBackendKind backend_kind() const noexcept override { return GpuBackendKind::Nvidia; }
    [[nodiscard]] StringRef backend_name() const noexcept override { return m_info.name; }
    [[nodiscard]] DisplayCaps display_caps() const noexcept override {
        return DisplayCaps{!m_cursor_ref.empty() && m_cursor_phys != 0u,
                           m_scanout_count >= 2u,
                           true,
                           false,
                           false,
                           7680u,
                           4320u};
    }
    [[nodiscard]] u32 display_width() const noexcept override { return m_fb.width; }
    [[nodiscard]] u32 display_height() const noexcept override { return m_fb.height; }
    [[nodiscard]] const FramebufferInfo& display_fb_info() const noexcept override { return m_fb; }
    [[nodiscard]] MutByteRef display_scanout_bytes() noexcept override {
        if (m_scanout_count == 0u) return {};
        return m_scanout_ref[back_scanout_index()];
    }
    [[nodiscard]] ByteRef display_scanout_bytes() const noexcept override {
        if (m_scanout_count == 0u) return {};
        const auto& r = m_scanout_ref[back_scanout_index()];
        return ByteRef(r.data(), r.size());
    }
    void display_flush_rect(u32 x, u32 y, u32 w, u32 h) noexcept override;
    void display_flush_full() noexcept override;
    [[nodiscard]] Error present_flip(u64 fb_phys, u32 pitch_bytes) noexcept override;
    [[nodiscard]] Error wait_vblank() noexcept override;
    void display_set_cursor_image(const u32* bgra64x64,
                                  u32 hot_x,
                                  u32 hot_y,
                                  u32 x,
                                  u32 y,
                                  bool visible) noexcept override;
    void display_move_cursor(u32 x, u32 y, bool visible) noexcept override;
    [[nodiscard]] Error display_set_backlight_percent(u8 percent) noexcept override;
    [[nodiscard]] u8 display_backlight_percent() const noexcept override { return m_backlight_pct; }

private:
    void flush_vram_bar1_locked() noexcept;
    void check_and_ack_exceptions_locked() noexcept;
    void wait_core_idle_and_committed_locked(bool wait_vsync_latch) noexcept;
    void wait_wndw_idle_locked() noexcept;
    void disable_secondary_window_locked(u32 sec_wndw) noexcept;
    void push_core_mthd(u16 method_off, const u32* vals, u32 count) noexcept;
    void kick_core_locked() noexcept;
    void push_wndw_mthd(u16 method_off, const u32* vals, u32 count) noexcept;
    void kick_wndw_locked() noexcept;
    void commit_core_cursor_locked(bool enable) noexcept;
    void update_cursor_pio_locked(u32 x, u32 y) noexcept;

    NvidiaChipInfo m_info{};
    GpuMmioIo* m_mmio = nullptr;
    LiveMmioIo m_live_mmio{};
    u8* m_mapped_bar0 = nullptr;
    usize m_mapped_bar0_bytes = 0u;
    u8* m_mapped_bar1 = nullptr;
    usize m_mapped_bar1_bytes = 0u;

    DmaBuffer m_inst_dma{};      // 64 KiB (64 KiB-aligned): RAMHT [0..0x1FFF] + gv100_dmaobj [0x2000..]
    DmaBuffer m_core_push_dma{}; // 4 KiB pushbuffer for Core DMA channel (chid 0)
    DmaBuffer m_wndw_push_dma{}; // 4 KiB pushbuffer for Window DMA channel (chid 1 + m_window)
    u32 m_core_put_dw = 0u;
    u32 m_wndw_put_dw = 0u;

    u32 m_head = 0u;
    u32 m_window = 0u;
    u32 m_sor = 0u;
    u64 m_vram_total_bytes = 0u;
    u32 m_chan_exceptions = 0u;
    bool m_using_vram_iso = false;
    bool m_bar1_virtual_vmm = false;

    DmaBuffer m_scanout_dma[kMaxScanouts]{};
    MutByteRef m_scanout_ref[kMaxScanouts]{};
    u64 m_scanout_phys[kMaxScanouts]{};
    u64 m_scanout_gpu_addr[kMaxScanouts]{};
    u32 m_scanout_count = 0u;
    u32 m_active_buf = 0u;

    DmaBuffer m_cursor_dma{};
    MutByteRef m_cursor_ref{};
    u64 m_cursor_phys = 0u;
    u64 m_cursor_gpu_addr = 0u;
    u32 m_cursor_hot_x = 0u;
    u32 m_cursor_hot_y = 0u;
    u32 m_cursor_x = 0u;
    u32 m_cursor_y = 0u;
    bool m_cursor_uploaded = false;
    bool m_cursor_enabled = false;
    u8 m_backlight_pct = 100u;

    FramebufferInfo m_fb{};
    mutable Mutex m_display_mu{};
    bool m_initialized = false;
};

} // namespace cmdeck
