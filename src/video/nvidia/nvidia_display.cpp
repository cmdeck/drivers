#include "cmdeck/drivers/nvidia_display.h"
#include "cmdeck/kernel/mmu.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

namespace {

constexpr u32 kMaxHeads = 8u;
constexpr u32 kMaxSors = 8u;
constexpr u32 kMaxWindows = 32u;

// BAR0 PRI global, PBUS & Virtual-Function BAR1 MMU control registers
constexpr usize kRegPmcBoot0 = 0x000000u;
constexpr usize kRegPmcBoot42 = 0x000A00u;
constexpr usize kRegPbusBar1Flush = 0x070000u; // bit 0 = trigger, bit 1 = pending
constexpr usize kRegVfnBar1Block = 0xB80F40u;  // Turing/Ampere/Ada BAR1_BLOCK: bit 31 = VIRTUAL VMM mode

// NV_PDISP Front-End (FE), Capabilities, Channel Control, and Interrupt registers
constexpr usize kRegDispInstCtrl = 0x610010u;       // bit 3 = enable, bits 1:0 = target (1=VRAM, 3=HOST)
constexpr usize kRegDispInstBaseHi64k = 0x610014u;  // phys_addr >> 16
constexpr usize kRegDispHwSysCap = 0x610060u;       // [7:0] head mask, [15:8] SOR mask
constexpr usize kRegDispHwWndwCap = 0x610064u;      // [31:0] window mask
constexpr usize kRegDispSwCapLock = 0x610078u;      // bit 0 = caps populated
constexpr usize kRegDispChanCtrlBase = 0x6104E0u;   // + chid * 4
constexpr usize kRegDispCoreStat = 0x610630u;       // [20:16] == 0x0B when idle
constexpr usize kRegDispChanStatBase = 0x610664u;   // + (chid - 1) * 4: [19:16] == 0x04 when idle
constexpr usize kRegDispPushAddrHiBase = 0x610B20u; // + chid * 0x10
constexpr usize kRegDispPushAddrLoBase = 0x610B24u; // + chid * 0x10: (phys >> 8) | target
constexpr usize kRegDispPushCfg0Base = 0x610B28u;   // + chid * 0x10: 0x00000001
constexpr usize kRegDispPushCfg1Base = 0x610B2Cu;   // + chid * 0x10: 0x00000040

constexpr usize kRegDispEvtStatHeadTimingBase = 0x611800u; // + head * 4: bit 1 = LAST_DATA, bit 2 = VBLANK
constexpr usize kRegDispIntrExcWin = 0x61184Cu;            // bit w = Window w exception pending (W1C)
constexpr usize kRegDispIntrExcWinIm = 0x611850u;          // bit w = WinImm w exception pending (W1C)
constexpr usize kRegDispIntrExcOther = 0x611854u;          // bit 0 = Core, bit (16+h) = Cursor h exception (W1C)
constexpr usize kRegDispFeExceptBase = 0x611020u;          // + chid * 12 (chid <= 32): write 0x90000000 to ACK
constexpr usize kRegDispCoreHeadStateBase = 0x612078u;     // + head * 0x800: [9:8] OPERATING_MODE (2 = AWAKE)

// Per-Head RG & POSTCOMP and Per-SOR hardware blocks
constexpr usize kRegHeadPostcompCapBase = 0x616140u; // + head * 0x800
constexpr usize kRegHeadRgCapBase = 0x616300u;       // + head * 0x800
constexpr usize kRegHeadRgLineBase = 0x616330u;      // + head * 0x800: [15:0] vline
constexpr usize kRegSorCapBase = 0x61C000u;          // + sor * 0x800
constexpr usize kRegSorPwmDivBase = 0x61C080u;       // + sor * 0x800
constexpr usize kRegSorPwmCtlBase = 0x61C084u;       // + sor * 0x800: bit 31 = trigger, [14:0] duty
constexpr usize kRegDispOwnerClaim = 0x6254E8u;      // bit 0 = claim, bit 1 = VBIOS/EFI owned
constexpr usize kRegIhubCapBase = 0x62E000u;
constexpr usize kRegWndwHwCapBase = 0x630100u;       // + wndw * 0x800

// GV100/TU102 SW_CAP export page (0x640000)
constexpr usize kRegSwCapSys = 0x640000u;
constexpr usize kRegSwCapWndwMask = 0x640004u;
constexpr usize kRegSwCapLockPin = 0x640008u;
constexpr usize kRegSwCapMisc = 0x64000Cu;
constexpr usize kRegSwCapIhubBase = 0x640010u;
constexpr usize kRegSwCapHeadRgBase = 0x640048u;     // + head * 0x20
constexpr usize kRegSwCapSorBase = 0x640144u;        // + sor * 0x08
constexpr usize kRegSwCapPostcompBase = 0x640680u;   // + head * 0x20
constexpr usize kRegSwCapWndwBase = 0x640780u;       // + wndw * 0x20

// Core Channel (chid = 0) User & Armed Shadow MMIO (0x680000, Armed = +0x8000)
constexpr usize kRegCoreUserBase = 0x680000u;
constexpr usize kRegCoreArmedBase = 0x688000u;
constexpr usize kCorePutOffset = 0x0000u;
constexpr usize kCoreGetOffset = 0x0004u;
constexpr usize kCoreGetRgScanLineBase = 0x0220u; // + head * 4: [15:0] line, bit 16 = VBLANK

// Window & Cursor Channel User MMIO (0x690000 + (chid - 1) * 0x1000)
constexpr usize kRegChanUserBase = 0x690000u;
constexpr usize kChanUserStride = 0x1000u;
constexpr usize kWndwArmedRelOffset = 0x0800u; // Armed Window state at 0x690A00 + wndw * 0x1000
constexpr u32 kCursorBaseChid = 73u;           // Cursor PIO channel chid = 73 + head

// Core DMA Class Methods (NVC57D / NVC67D / NVC77D)
constexpr u16 kCoreMthdUpdate = 0x0200u;
constexpr u16 kCoreMthdSetCtxDmaNotifier = 0x0208u;
constexpr u16 kCoreMthdSetNotifierCtrl = 0x020Cu;
constexpr u16 kCoreMthdSetInterlockFlags = 0x0218u;    // followed by +4 WNDW_INTERLOCK_FLAGS (0x021C)
constexpr u16 kCoreSorSetControlBase = 0x0300u;        // + sor * 0x20
constexpr u16 kCoreWndwSetControlBase = 0x1000u;       // + wndw * 0x80
constexpr u16 kCoreWndwSetFmtBoundsBase = 0x1004u;     // + wndw * 0x80 (followed by +4 ROTATED_FMT_BOUNDS)
constexpr u16 kCoreWndwSetUsageBoundsBase = 0x1010u;   // + wndw * 0x80
constexpr u16 kCoreHeadSetUsageBoundsBase = 0x2030u;   // + head * 0x400
constexpr u16 kCoreHeadSetViewportInBase = 0x204Cu;    // + head * 0x400
constexpr u16 kCoreHeadSetViewportOutBase = 0x2058u;   // + head * 0x400
constexpr u16 kCoreHeadSetRasterBlankEndBase = 0x206Cu;// + head * 0x400
constexpr u16 kCoreHeadSetRasterBlankStartBase = 0x2070u;
constexpr u16 kCoreHeadSetCtxDmaCursor0Base = 0x2088u; // + head * 0x400
constexpr u16 kCoreHeadSetCtxDmaCursor1Base = 0x208Cu; // + head * 0x400
constexpr u16 kCoreHeadSetOffsetCursor0Base = 0x2090u; // + head * 0x400
constexpr u16 kCoreHeadSetControlCursorBase = 0x209Cu; // + head * 0x400 (followed by +4 CURSOR_COMPOSITION)
constexpr u16 kCoreHeadSetCtxDmaCrcBase = 0x2180u;     // + head * 0x400
constexpr u16 kCoreHeadSetCtxDmaOlutBase = 0x2288u;    // + head * 0x400

// Window DMA Class Methods (NVC57E / NVC67E)
constexpr u16 kWndwMthdUpdate = 0x0200u;
constexpr u16 kWndwMthdSetCtxDmaSemaphore = 0x0218u;
constexpr u16 kWndwMthdSetCtxDmaNotifier = 0x021Cu;
constexpr u16 kWndwMthdSetSize = 0x0224u;              // followed by STORAGE (0x228), PARAMS (0x22C), PLANAR_STORAGE (0x230)
constexpr u16 kWndwMthdSetPlanarStorage0 = 0x0230u;
constexpr u16 kWndwMthdSetCtxDmaIso0 = 0x0240u;
constexpr u16 kWndwMthdSetOffset0 = 0x0260u;
constexpr u16 kWndwMthdSetPointIn0 = 0x0290u;
constexpr u16 kWndwMthdSetSizeIn = 0x0298u;
constexpr u16 kWndwMthdSetSizeOut = 0x02A4u;
constexpr u16 kWndwMthdSetCompControl = 0x02ECu;       // followed by CONST_ALPHA (0x2F0), FACTOR_SELECT (0x2F4)
constexpr u16 kWndwMthdSetPresentControl = 0x0308u;
constexpr u16 kWndwMthdSetCtxDmaAcqSem = 0x0338u;      // Ampere/Ada only
constexpr u16 kWndwMthdSetInterlockFlags = 0x0370u;    // followed by +4 WNDW_INTERLOCK_FLAGS (0x0374)
constexpr u16 kWndwMthdSetCtxDmaIlut = 0x0444u;
constexpr u16 kWndwMthdSetCtxDmaTmoLut = 0x0528u;

// Cursor PIO Class Methods (NVC37A / NVC57A / NVC67A)
constexpr usize kCursPioFree = 0x0008u;
constexpr usize kCursPioUpdate = 0x0200u;
constexpr usize kCursPioSetPointOut0 = 0x0208u;

// Surface formats
constexpr u32 kNvFormatA8R8G8B8 = 0xCFu;
constexpr u32 kNvFormatX8R8G8B8 = 0xE6u;

// Display Instance Memory layout (64 KiB, 64 KiB-aligned; RAMHT occupies [0x0000..0x1FFF])
constexpr usize kInstMemPages = 16u;       // 64 KiB
constexpr u32 kRamhtBits = 10u;            // log2(1024)
constexpr u32 kRamhtEntries = 1024u;
constexpr usize kCoreDmaObjOffset = 0x2000u;
constexpr usize kWndwDmaObjOffset = 0x2020u;

// Pushbuffer constants (4 KiB = 1024 dwords)
constexpr u32 kPushWrapThresholdDw = 960u;
constexpr u32 kDmaOpJump0 = 0x20000000u; // OPCODE_JUMP (1 << 29) | target 0

[[nodiscard]] constexpr bool is_pow2_usize(usize v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

[[nodiscard]] constexpr u32 encode_inc_method_hdr(u16 method_byte_off, u32 count) noexcept {
    return ((count & 0x3FFu) << 18) | (as<u32>(method_byte_off) & 0x3FFCu);
}

[[nodiscard]] constexpr u32 ramht_hash_10(u32 chid, u32 handle) noexcept {
    u32 hash = 0u;
    u32 h = handle;
    while (h != 0u) {
        hash ^= (h & ((1u << kRamhtBits) - 1u));
        h >>= kRamhtBits;
    }
    hash ^= (chid << (kRamhtBits - 4u));
    return hash & (kRamhtEntries - 1u);
}

void write_u32_le(u8* dst, u32 val) noexcept {
    mem_copy(dst, &val, sizeof(val));
}

u32 read_u32_le(const u8* src) noexcept {
    u32 val = 0u;
    mem_copy(&val, src, sizeof(val));
    return val;
}

void populate_gv100_dmaobj(u8* inst_base, usize obj_offset, bool is_vram) noexcept {
    // gv100_dmaobj: 24 bytes (6 dwords), start/limit shifted right by 8 (48-bit span)
    // flags0: TARGET_VRAM (1) or TARGET_PCI (2) | RW (4) | PAGE_SP (0x40), kind=0 (pitch linear)
    const u32 flags0 = (is_vram ? 0x00000001u : 0x00000002u) | 0x00000004u | 0x00000040u;
    u8* p = inst_base + obj_offset;
    write_u32_le(p + 0x00u, flags0);
    write_u32_le(p + 0x04u, 0x00000000u); // start_lo (>> 8)
    write_u32_le(p + 0x08u, 0x00000000u); // start_hi (>> 8)
    write_u32_le(p + 0x0Cu, 0xFFFFFFFFu); // limit_lo (>> 8)
    write_u32_le(p + 0x10u, 0x000000FFu); // limit_hi (>> 8) -> 48-bit address limit
    write_u32_le(p + 0x14u, 0x00000000u);
}

bool insert_ramht_entry(u8* inst_base, u32 chid, u32 handle, usize dmaobj_offset) noexcept {
    const u32 start = ramht_hash_10(chid, handle);
    u32 slot = start;
    do {
        u8* entry = inst_base + as<usize>(slot) * 8u;
        if (read_u32_le(entry + 4u) == 0u) {
            const u32 context = (chid << 25) | (as<u32>(dmaobj_offset) << 9) | 0x00000040u;
            write_u32_le(entry + 0u, handle);
            write_u32_le(entry + 4u, context);
            return true;
        }
        slot = (slot + 1u) & (kRamhtEntries - 1u);
    } while (slot != start);
    return false;
}

void quiesce_dmac_channel(GpuMmioIo& bar0, u32 chid) noexcept {
    const usize ctrl_reg = kRegDispChanCtrlBase + as<usize>(chid) * 4u;
    const u32 cur = bar0.read32(ctrl_reg);
    if ((cur & 0x03u) == 0u) return;
    bar0.write32(ctrl_reg, cur & ~0x10u);
    for (u32 spin = 0u; spin < 200u; ++spin) {
        if (chid == 0u) {
            const u32 st = bar0.read32(kRegDispCoreStat);
            if (st == 0u || (st & 0x001F0000u) == 0x000B0000u) break;
        } else {
            const u32 st = bar0.read32(kRegDispChanStatBase + as<usize>(chid - 1u) * 4u);
            if (st == 0u || (st & 0x000F0000u) == 0x00040000u) break;
        }
        bar0.udelay(25u);
    }
    bar0.write32(ctrl_reg, bar0.read32(ctrl_reg) & ~0x03u);
}

void start_dmac_channel(GpuMmioIo& bar0, u32 chid, u64 pushbuf_phys) noexcept {
    const usize poff = as<usize>(chid) * 0x10u;
    const usize coff = as<usize>(chid) * 4u;
    const usize user_base = (chid == 0u)
                                ? kRegCoreUserBase
                                : (kRegChanUserBase + as<usize>(chid - 1u) * kChanUserStride);
    // Pushbuffer descriptor in coherent host DMA memory (TARGET_HOST = 0x3)
    const u64 push_desc = (pushbuf_phys >> 8) | 0x3ULL;
    bar0.write32(kRegDispPushAddrLoBase + poff, as<u32>(push_desc & 0xFFFFFFFFULL));
    bar0.write32(kRegDispPushAddrHiBase + poff, as<u32>(push_desc >> 32));
    bar0.write32(kRegDispPushCfg0Base + poff, 0x00000001u);
    bar0.write32(kRegDispPushCfg1Base + poff, 0x00000040u);

    bar0.write32(kRegDispChanCtrlBase + coff, bar0.read32(kRegDispChanCtrlBase + coff) | 0x00000010u);
    bar0.write32(user_base + kCorePutOffset, 0u);
    bar0.write32(kRegDispChanCtrlBase + coff, 0x00000013u);

    for (u32 spin = 0u; spin < 200u; ++spin) {
        if (chid == 0u) {
            const u32 st = bar0.read32(kRegDispCoreStat);
            if (st == 0u || (st & 0x001F0000u) == 0x000B0000u) break;
        } else {
            const u32 st = bar0.read32(kRegDispChanStatBase + as<usize>(chid - 1u) * 4u);
            if (st == 0u || (st & 0x000F0000u) == 0x00040000u) break;
        }
        bar0.udelay(25u);
    }
}

void start_cursor_pio_channel(GpuMmioIo& bar0, u32 head) noexcept {
    const u32 chid = kCursorBaseChid + head;
    const usize ctrl_reg = kRegDispChanCtrlBase + as<usize>(chid) * 4u;
    bar0.write32(ctrl_reg, 0x00000001u);
    for (u32 spin = 0u; spin < 200u; ++spin) {
        const u32 st = bar0.read32(kRegDispChanStatBase + as<usize>(chid - 1u) * 4u);
        if (st == 0u || (st & 0x00070000u) == 0x00040000u) break;
        bar0.udelay(25u);
    }
}

void export_sw_caps_if_needed(GpuMmioIo& bar0, u32 head_mask, u32 sor_mask, u32 wndw_mask) noexcept {
    if ((bar0.read32(kRegDispSwCapLock) & 1u) != 0u) {
        return;
    }
    bar0.write32(kRegSwCapLockPin, 0x00000021u);
    for (u32 s = 0u; s < kMaxSors; ++s) {
        if ((sor_mask & (1u << s)) == 0u) continue;
        const u32 cap = bar0.read32(kRegSorCapBase + as<usize>(s) * 0x800u);
        bar0.write32(kRegSwCapSys, bar0.read32(kRegSwCapSys) | (0x00000100u << s));
        bar0.write32(kRegSwCapSorBase + as<usize>(s) * 8u, cap);
    }
    for (u32 h = 0u; h < kMaxHeads; ++h) {
        if ((head_mask & (1u << h)) == 0u) continue;
        const u32 rg = bar0.read32(kRegHeadRgCapBase + as<usize>(h) * 0x800u);
        bar0.write32(kRegSwCapHeadRgBase + as<usize>(h) * 0x20u, rg);
        for (usize j = 0u; j < 5u * 4u; j += 4u) {
            const u32 pc = bar0.read32(kRegHeadPostcompCapBase + as<usize>(h) * 0x800u + j);
            bar0.write32(kRegSwCapPostcompBase + as<usize>(h) * 0x20u + j, pc);
        }
    }
    for (u32 w = 0u; w < kMaxWindows; ++w) {
        if ((wndw_mask & (1u << w)) == 0u) continue;
        bar0.write32(kRegSwCapWndwMask, bar0.read32(kRegSwCapWndwMask) | (1u << w));
        for (usize j = 0u; j < 6u * 4u; j += 4u) {
            const u32 wc = bar0.read32(kRegWndwHwCapBase + as<usize>(w) * 0x800u + j);
            bar0.write32(kRegSwCapWndwBase + as<usize>(w) * 0x20u + j, wc);
        }
    }
    bar0.write32(kRegSwCapMisc, bar0.read32(kRegSwCapMisc) | 0x00000100u);
    for (u32 i = 0u; i < 3u; ++i) {
        const u32 ic = bar0.read32(kRegIhubCapBase + as<usize>(i) * 4u);
        bar0.write32(kRegSwCapIhubBase + as<usize>(i) * 4u, ic);
    }
    bar0.write32(kRegDispSwCapLock, bar0.read32(kRegDispSwCapLock) | 1u);
}

} // namespace

Error NvidiaDisplayDevice::init_mmio(PageBitmapAllocator& pages,
                                     GpuMmioIo& bar0,
                                     MutByteRef visible_vram,
                                     u64 vram_phys_base,
                                     u16 device_id,
                                     const NvidiaDisplayInitOptions& opts) noexcept {
    shutdown();
    if (bar0.window_size() < 0x700000u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    // 1. Identify Turing / Ampere / Ada / Blackwell architecture via NV_PMC_BOOT_0 / BOOT_42 + PCI Device ID.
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

    m_mmio = &bar0;
    m_vram_total_bytes = query_nvidia_vram_bytes(bar0, m_info.arch);

    const u32 sys_cap = bar0.read32(kRegDispHwSysCap);
    const u32 head_mask = ((sys_cap & 0xFFu) != 0u) ? (sys_cap & 0xFFu) : 0x0Fu;
    const u32 sor_mask = (((sys_cap >> 8) & 0xFFu) != 0u) ? ((sys_cap >> 8) & 0xFFu) : 0x0Fu;
    const u32 raw_wndw_mask = bar0.read32(kRegDispHwWndwCap);
    const u32 wndw_mask = (raw_wndw_mask != 0u) ? raw_wndw_mask : 0xFFu;

    // 2. Discover active UEFI GOP head, SOR, window, resolution, pitch, and boot VRAM offset.
    bool found_active = false;
    u32 chosen_head = 0u;
    u32 chosen_sor = 0u;
    for (u32 s = 0u; s < kMaxSors; ++s) {
        if ((sor_mask & (1u << s)) == 0u) continue;
        const u32 sor_arm = bar0.read32(kRegCoreArmedBase + kCoreSorSetControlBase + as<usize>(s) * 0x20u);
        const u32 owner_mask = sor_arm & 0xFFu;
        if (owner_mask != 0u) {
            for (u32 h = 0u; h < kMaxHeads; ++h) {
                if ((owner_mask & (1u << h)) != 0u) {
                    chosen_head = h;
                    chosen_sor = s;
                    found_active = true;
                    break;
                }
            }
            if (found_active) break;
        }
    }

    if (!found_active) {
        for (u32 h = 0u; h < kMaxHeads; ++h) {
            if ((head_mask & (1u << h)) == 0u) continue;
            const u32 hstate = bar0.read32(kRegDispCoreHeadStateBase + as<usize>(h) * 0x800u);
            const u32 op_mode = (hstate >> 8) & 0x03u;
            const u32 vp_in = bar0.read32(kRegCoreArmedBase + kCoreHeadSetViewportInBase + as<usize>(h) * 0x400u);
            if (op_mode != 0u || vp_in != 0u) {
                chosen_head = h;
                found_active = true;
                break;
            }
        }
    }

    if (opts.require_active_head && !found_active) {
        shutdown();
        return Error{ErrorCode::NotFound, 0};
    }

    m_head = chosen_head;
    m_sor = chosen_sor;

    u32 width = (opts.pref_width >= 64u) ? opts.pref_width : 1280u;
    u32 height = (opts.pref_height >= 64u) ? opts.pref_height : 800u;
    const usize arm_head_base = kRegCoreArmedBase + as<usize>(m_head) * 0x400u;
    const u32 vp_in = bar0.read32(arm_head_base + kCoreHeadSetViewportInBase);
    const u32 vp_out = bar0.read32(arm_head_base + kCoreHeadSetViewportOutBase);
    const u32 vpw = vp_in & 0x7FFFu;
    const u32 vph = (vp_in >> 16) & 0x7FFFu;
    if (vpw >= 64u && vph >= 64u && vpw <= 7680u && vph <= 4320u) {
        width = vpw;
        height = vph;
    } else {
        const u32 ow = vp_out & 0x7FFFu;
        const u32 oh = (vp_out >> 16) & 0x7FFFu;
        if (ow >= 64u && oh >= 64u && ow <= 7680u && oh <= 4320u) {
            width = ow;
            height = oh;
        } else {
            const u32 be = bar0.read32(arm_head_base + kCoreHeadSetRasterBlankEndBase);
            const u32 bs = bar0.read32(arm_head_base + kCoreHeadSetRasterBlankStartBase);
            const u32 be_x = be & 0x7FFFu;
            const u32 be_y = (be >> 16) & 0x7FFFu;
            const u32 bs_x = bs & 0x7FFFu;
            const u32 bs_y = (bs >> 16) & 0x7FFFu;
            if (bs_x > be_x && bs_y > be_y) {
                const u32 rw = bs_x - be_x;
                const u32 rh = bs_y - be_y;
                if (rw >= 64u && rh >= 64u && rw <= 7680u && rh <= 4320u) {
                    width = rw;
                    height = rh;
                }
            }
        }
    }

    // Locate armed Window owned by m_head (fallback to static mapping head * 2).
    u32 chosen_wndw = m_head * 2u;
    bool wndw_found = false;
    u32 armed_pitch_bytes = 0u;
    u64 armed_vram_off = 0u;
    for (u32 w = 0u; w < kMaxWindows; ++w) {
        if ((wndw_mask & (1u << w)) == 0u) continue;
        const u32 wctl = bar0.read32(kRegCoreArmedBase + kCoreWndwSetControlBase + as<usize>(w) * 0x80u);
        if ((wctl & 0x0Fu) != m_head) continue;
        const usize warm = kRegChanUserBase + as<usize>(w) * kChanUserStride + kWndwArmedRelOffset;
        const u32 whandle = bar0.read32(warm + kWndwMthdSetCtxDmaIso0);
        const u32 wsize = bar0.read32(warm + kWndwMthdSetSize);
        const u32 ww = wsize & 0xFFFFu;
        const u32 wh = (wsize >> 16) & 0xFFFFu;
        if (!wndw_found || whandle != 0u) {
            chosen_wndw = w;
            wndw_found = true;
            if (ww >= 64u && wh >= 64u && ww <= 7680u && wh <= 4320u && vp_in == 0u) {
                width = ww;
                height = wh;
            }
            const u32 p64 = bar0.read32(warm + kWndwMthdSetPlanarStorage0) & 0x1FFFu;
            if (p64 * 64u >= width * 4u) {
                armed_pitch_bytes = p64 * 64u;
            }
            armed_vram_off = as<u64>(bar0.read32(warm + kWndwMthdSetOffset0)) << 8;
            if (whandle != 0u) break;
        }
    }
    m_window = chosen_wndw;

    const u32 raw_pitch = (armed_pitch_bytes >= width * 4u)
                              ? armed_pitch_bytes
                              : ((opts.pref_pitch_bytes >= width * 4u) ? opts.pref_pitch_bytes : (width * 4u));
    // NVDisplay SET_PLANAR_STORAGE_PITCH is encoded in 64-byte blocks.
    const u32 pitch_bytes = (raw_pitch + 63u) & ~63u;

    // 3. Allocate 64 KiB Display Instance Memory (RAMHT + DMA objects) and 4 KiB Core/Window pushbuffers.
    auto inst_r = DmaBuffer::alloc(pages, kInstMemPages, kInstMemPages);
    if (inst_r.is_err()) {
        shutdown();
        return inst_r.error();
    }
    m_inst_dma = keel::move(inst_r.value());

    auto core_push_r = DmaBuffer::alloc(pages, 1u, 1u);
    auto wndw_push_r = DmaBuffer::alloc(pages, 1u, 1u);
    if (core_push_r.is_err() || wndw_push_r.is_err()) {
        shutdown();
        return Error{ErrorCode::OutOfRange, 0};
    }
    m_core_push_dma = keel::move(core_push_r.value());
    m_wndw_push_dma = keel::move(wndw_push_r.value());

    // 4. Allocate 2-3 linear scanout buffers + 64x64 cursor buffer.
    //    Guard against UEFI GOP Virtual BAR1 VMM mode (0xB80F40 bit 31 = 1), where UEFI page tables
    //    may map only a single boot framebuffer inside BAR1 (leaving second buffer + cursor unmapped).
    m_bar1_virtual_vmm = (bar0.window_size() >= kRegVfnBar1Block + 4u) &&
                         ((bar0.read32(kRegVfnBar1Block) & 0x80000000u) != 0u);

    const u32 req_bufs = (opts.scanout_buffers < 2u)
                             ? 2u
                             : ((opts.scanout_buffers > kMaxScanouts) ? kMaxScanouts : opts.scanout_buffers);
    const usize buf_bytes = as<usize>(pitch_bytes) * as<usize>(height);
    const usize buf_aligned = (buf_bytes + PageBitmapAllocator::kPageSize - 1u) &
                              ~(PageBitmapAllocator::kPageSize - 1u);
    const usize buf_pages = buf_aligned / PageBitmapAllocator::kPageSize;
    constexpr usize kCursorBytes = as<usize>(kCursorSize) * as<usize>(kCursorSize) * 4u;

    m_scanout_count = 0u;
    if (!m_bar1_virtual_vmm &&
        !visible_vram.empty() &&
        visible_vram.size() >= buf_aligned * as<usize>(req_bufs) + kCursorBytes) {
        u64 vram_aperture_base = 0u;
        if (opts.boot_fb_phys >= vram_phys_base &&
            opts.boot_fb_phys < vram_phys_base + as<u64>(visible_vram.size())) {
            const u64 bar1_rel = opts.boot_fb_phys - vram_phys_base;
            if (armed_vram_off >= bar1_rel) {
                vram_aperture_base = armed_vram_off - bar1_rel;
            }
        } else if (armed_vram_off != 0u && is_pow2_usize(visible_vram.size())) {
            vram_aperture_base = armed_vram_off & ~as<u64>(visible_vram.size() - 1u);
        }

        usize off = 0u;
        for (u32 i = 0u; i < req_bufs; ++i) {
            m_scanout_ref[i] = MutByteRef(visible_vram.data() + off, buf_bytes);
            m_scanout_phys[i] = vram_phys_base + as<u64>(off);
            m_scanout_gpu_addr[i] = vram_aperture_base + as<u64>(off);
            off += buf_aligned;
            ++m_scanout_count;
        }
        m_cursor_ref = MutByteRef(visible_vram.data() + off, kCursorBytes);
        m_cursor_phys = vram_phys_base + as<u64>(off);
        m_cursor_gpu_addr = vram_aperture_base + as<u64>(off);
        m_using_vram_iso = true;
    } else {
        for (u32 i = 0u; i < req_bufs; ++i) {
            auto d = DmaBuffer::alloc(pages, buf_pages, 1u);
            if (d.is_err()) break;
            m_scanout_dma[m_scanout_count] = keel::move(d.value());
            m_scanout_ref[m_scanout_count] = MutByteRef(m_scanout_dma[m_scanout_count].virt(), buf_bytes);
            m_scanout_phys[m_scanout_count] = m_scanout_dma[m_scanout_count].phys();
            m_scanout_gpu_addr[m_scanout_count] = m_scanout_dma[m_scanout_count].phys();
            ++m_scanout_count;
        }
        auto cd = DmaBuffer::alloc(pages, kCursorBytes / PageBitmapAllocator::kPageSize, 1u);
        if (cd.is_ok()) {
            m_cursor_dma = keel::move(cd.value());
            m_cursor_ref = m_cursor_dma.bytes();
            m_cursor_phys = m_cursor_dma.phys();
            m_cursor_gpu_addr = m_cursor_dma.phys();
        }
        m_using_vram_iso = false;
    }

    if (m_scanout_count == 0u) {
        shutdown();
        return Error{ErrorCode::OutOfRange, 0};
    }

    // 5. Build RAMHT + Core/Window ISO Context DMA objects in Display Instance Memory.
    u8* inst_ptr = m_inst_dma.virt();
    mem_zero(inst_ptr, m_inst_dma.size_bytes());
    populate_gv100_dmaobj(inst_ptr, kCoreDmaObjOffset, m_using_vram_iso);
    populate_gv100_dmaobj(inst_ptr, kWndwDmaObjOffset, m_using_vram_iso);
    if (!insert_ramht_entry(inst_ptr, 0u, kCoreIsoDmaHandle, kCoreDmaObjOffset) ||
        !insert_ramht_entry(inst_ptr, 1u + m_window, kWindowIsoDmaHandle, kWndwDmaObjOffset)) {
        shutdown();
        return Error{ErrorCode::InvalidArgument, 0};
    }
    dma_clean_cache_range(inst_ptr, kWndwDmaObjOffset + 32u);

    // 6. Claim display ownership from VBIOS/EFI, export SW_CAP if needed, and bind Instance Memory.
    if ((bar0.read32(kRegDispOwnerClaim) & 0x02u) != 0u) {
        bar0.write32(kRegDispOwnerClaim, bar0.read32(kRegDispOwnerClaim) & ~0x01u);
        for (u32 spin = 0u; spin < 400u; ++spin) {
            if ((bar0.read32(kRegDispOwnerClaim) & 0x02u) == 0u) break;
            bar0.udelay(50u);
        }
    }
    export_sw_caps_if_needed(bar0, head_mask, sor_mask, wndw_mask);

    quiesce_dmac_channel(bar0, 0u);
    quiesce_dmac_channel(bar0, 1u + m_window);

    // Clear any stale pre-boot exception latches before bringing up our channels.
    m_chan_exceptions = 0u;
    const u32 pre_exc_win = bar0.read32(kRegDispIntrExcWin);
    if (pre_exc_win != 0u) bar0.write32(kRegDispIntrExcWin, pre_exc_win);
    const u32 pre_exc_wim = bar0.read32(kRegDispIntrExcWinIm);
    if (pre_exc_wim != 0u) bar0.write32(kRegDispIntrExcWinIm, pre_exc_wim);
    const u32 pre_exc_oth = bar0.read32(kRegDispIntrExcOther);
    if (pre_exc_oth != 0u) bar0.write32(kRegDispIntrExcOther, pre_exc_oth);

    // Bind Display Instance Memory in coherent host RAM (bit 3 = enable | 0x3 = TARGET_HOST).
    bar0.write32(kRegDispInstCtrl, 0x0000000Bu);
    bar0.write32(kRegDispInstBaseHi64k, as<u32>(m_inst_dma.phys() >> 16));

    start_dmac_channel(bar0, 0u, m_core_push_dma.phys());
    m_core_put_dw = 0u;
    m_wndw_put_dw = 0u;

    // 7. Sanitize Core DMA handles across ALL heads in head_mask (prevent UNRESOLVABLE_HANDLE if VBIOS/UEFI
    //    left LUT/CRC/Cursor handles on another head), assign Window -> Head, allow 64x64 cursor, and commit
    //    Core synchronously BEFORE starting or updating Window channels.
    const u32 zero = 0u;
    const u32 curs_off_ctl = kNvFormatA8R8G8B8; // ENABLE=0, A8R8G8B8
    push_core_mthd(kCoreMthdSetCtxDmaNotifier, &zero, 1u);
    push_core_mthd(kCoreMthdSetNotifierCtrl, &zero, 1u);

    for (u32 h = 0u; h < kMaxHeads; ++h) {
        if ((head_mask & (1u << h)) == 0u) continue;
        const u16 hoff = as<u16>(h * 0x400u);
        push_core_mthd(as<u16>(kCoreHeadSetCtxDmaCursor0Base + hoff), &zero, 1u);
        push_core_mthd(as<u16>(kCoreHeadSetCtxDmaCursor1Base + hoff), &zero, 1u);
        push_core_mthd(as<u16>(kCoreHeadSetCtxDmaCrcBase + hoff), &zero, 1u);
        push_core_mthd(as<u16>(kCoreHeadSetCtxDmaOlutBase + hoff), &zero, 1u);
        push_core_mthd(as<u16>(kCoreHeadSetControlCursorBase + hoff), &curs_off_ctl, 1u);
    }

    const u16 h_off = as<u16>(m_head * 0x400u);
    const u32 arm_hbounds = bar0.read32(arm_head_base + kCoreHeadSetUsageBoundsBase);
    const u32 cur_usage = arm_hbounds & 0x07u;
    const u32 new_hbounds = (arm_hbounds & ~0x07u) | ((cur_usage < 2u) ? 2u : cur_usage); // >= W64_H64 (2)
    push_core_mthd(as<u16>(kCoreHeadSetUsageBoundsBase + h_off), &new_hbounds, 1u);

    const u16 w_off = as<u16>(m_window * 0x80u);
    const u32 w_owner = m_head & 0x07u;
    const u32 w_fmt_bounds[2] = {0x0000000Fu, 0x00000000u}; // RGB packed 1/2/4/8 BPP, no rotated
    const u32 w_usage_bounds = 0x00117FFFu;                 // MAX_PIXELS=0x7FFF | ILUT_ALLOWED | TAPS_2
    push_core_mthd(as<u16>(kCoreWndwSetControlBase + w_off), &w_owner, 1u);
    push_core_mthd(as<u16>(kCoreWndwSetFmtBoundsBase + w_off), w_fmt_bounds, 2u);
    push_core_mthd(as<u16>(kCoreWndwSetUsageBoundsBase + w_off), &w_usage_bounds, 1u);

    const u32 interlocks[2] = {0u, 0u};
    const u32 core_upd = 0x00000001u;
    push_core_mthd(kCoreMthdSetInterlockFlags, interlocks, 2u);
    push_core_mthd(kCoreMthdUpdate, &core_upd, 1u);
    kick_core_locked();
    wait_core_idle_and_committed_locked(found_active);

    // 7b. If UEFI GOP left any secondary overlay/splash window armed on m_head (w != m_window),
    //     clear its ISO surface handle cleanly on its own Window channel so it cannot occlude m_window.
    for (u32 w = 0u; w < kMaxWindows; ++w) {
        if (w == m_window || (wndw_mask & (1u << w)) == 0u) continue;
        const u32 wctl = bar0.read32(kRegCoreArmedBase + kCoreWndwSetControlBase + as<usize>(w) * 0x80u);
        if ((wctl & 0x0Fu) != m_head) continue;
        const usize warm = kRegChanUserBase + as<usize>(w) * kChanUserStride + kWndwArmedRelOffset;
        if (bar0.read32(warm + kWndwMthdSetCtxDmaIso0) != 0u) {
            disable_secondary_window_locked(w);
        }
    }

    start_dmac_channel(bar0, 1u + m_window, m_wndw_push_dma.phys());
    start_cursor_pio_channel(bar0, m_head);
    m_wndw_put_dw = 0u;

    // 8. Program Window DMA channel static state and commit initial scanout buffer [0].
    push_wndw_mthd(kWndwMthdSetCtxDmaSemaphore, &zero, 1u);
    push_wndw_mthd(kWndwMthdSetCtxDmaNotifier, &zero, 1u);
    push_wndw_mthd(kWndwMthdSetCtxDmaIlut, &zero, 1u);
    push_wndw_mthd(kWndwMthdSetCtxDmaTmoLut, &zero, 1u);
    if (m_info.arch != NvidiaArch::Turing) {
        push_wndw_mthd(kWndwMthdSetCtxDmaAcqSem, &zero, 1u);
    }

    const u32 comp_vals[3] = {
        0x00000000u, // COLOR_KEY_SELECT=DISABLE, DEPTH=0
        0x000000FFu, // K1=0xFF, K2=0x00
        0x00000011u, // SRC_COLOR_FACTOR = ONE (1) for match/no-match, DST = ZERO (0)
    };
    push_wndw_mthd(kWndwMthdSetCompControl, comp_vals, 3u);

    const u32 present_imm = 0x00000010u; // MIN_PRESENT_INTERVAL=0, BEGIN_MODE=IMMEDIATE (1 << 4)
    const u32 size_wh = ((height & 0xFFFFu) << 16) | (width & 0xFFFFu);
    // Turing NVC57E requires bit 4 (MEMORY_LAYOUT_PITCH = 1); Ampere/Ada NVC67E omits bit 4 (uses dmaobj kind=0).
    const u32 storage = (m_info.arch == NvidiaArch::Turing) ? 0x00000010u : 0x00000000u;
    const u32 params = kNvFormatX8R8G8B8; // Opaque X8R8G8B8 linear scanout
    const u32 planar_pitch = (pitch_bytes >> 6) & 0x1FFFu;
    const u32 size_vals[4] = {size_wh, storage, params, planar_pitch};
    const u32 iso_handle = kWindowIsoDmaHandle;
    const u32 surf_off = as<u32>(m_scanout_gpu_addr[0] >> 8);
    const u32 pt_in = 0u;
    const u32 size_in_out = ((height & 0x7FFFu) << 16) | (width & 0x7FFFu);
    const u32 wndw_upd = 0x00000001u;

    push_wndw_mthd(kWndwMthdSetPresentControl, &present_imm, 1u);
    push_wndw_mthd(kWndwMthdSetSize, size_vals, 4u);
    push_wndw_mthd(kWndwMthdSetCtxDmaIso0, &iso_handle, 1u);
    push_wndw_mthd(kWndwMthdSetOffset0, &surf_off, 1u);
    push_wndw_mthd(kWndwMthdSetPointIn0, &pt_in, 1u);
    push_wndw_mthd(kWndwMthdSetSizeIn, &size_in_out, 1u);
    push_wndw_mthd(kWndwMthdSetSizeOut, &size_in_out, 1u);
    push_wndw_mthd(kWndwMthdSetInterlockFlags, interlocks, 2u);
    push_wndw_mthd(kWndwMthdUpdate, &wndw_upd, 1u);
    kick_wndw_locked();
    wait_wndw_idle_locked();

    m_fb = FramebufferInfo{};
    m_fb.phys_base = m_scanout_phys[0];
    m_fb.width = width;
    m_fb.height = height;
    m_fb.pitch_bytes = pitch_bytes;
    m_fb.dpi_hint = opts.pref_dpi;
    m_fb.format = PixelFormat::Bgra8888;
    m_active_buf = 0u;
    m_initialized = true;
    return Error::ok();
}

Error NvidiaDisplayDevice::init_pci(PageBitmapAllocator& pages,
                                    PcieBus& bus,
                                    const PcieDeviceInfo& dev,
                                    const NvidiaDisplayInitOptions& opts) noexcept {
#if defined(KEEL_FREESTANDING)
    shutdown();
    if (dev.vendor_id != kNvidiaPciVendorId) {
        return Error{ErrorCode::NotFound, 0};
    }

    const u16 cmd = bus.read_cfg16(dev.bdf, 0x04u);
    bus.write_cfg16(dev.bdf, 0x04u, as<u16>(cmd | 0x06u));

    // NVIDIA BAR0 is always a 16 MiB (0x01000000) MMIO PRI aperture.
    // PcieBus preserves active boot GPU BARs with size == 0 to avoid momentarily blanking GOP scanout.
    const u64 bar0_phys = dev.bars[0].phys_addr;
    const u64 raw_bar0_sz = (dev.bars[0].size == 0u) ? 0x01000000ULL : dev.bars[0].size;
    const usize bar0_bytes = as<usize>((raw_bar0_sz > 0x01000000ULL) ? 0x01000000ULL : raw_bar0_sz);
    if (bar0_phys == 0u || bar0_bytes < 0x800000u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    auto bar0_r = mmu_map_mmio(bar0_phys, bar0_bytes);
    if (bar0_r.is_err()) return bar0_r.error();
    m_mapped_bar0 = static_cast<u8*>(bar0_r.value());
    m_mapped_bar0_bytes = bar0_bytes;
    m_live_mmio = LiveMmioIo(m_mapped_bar0, m_mapped_bar0_bytes);

    // NVIDIA BAR1 (bars[1], 64-bit prefetchable) is the CPU-visible VRAM aperture (>= 256 MiB on GeForce/RTX).
    // Only map BAR1 WC when BAR1 is in physical 1:1 mode (0xB80F40 bit 31 == 0); if UEFI GOP enabled
    // Virtual BAR1 VMM translation, init_mmio automatically uses coherent Host DMA scanout buffers.
    MutByteRef vram{};
    const u64 bar1_phys = dev.bars[1].phys_addr;
    const u64 raw_bar1_sz = (dev.bars[1].size == 0u) ? 0x10000000ULL : dev.bars[1].size;
    const bool bar1_virtual = (m_mapped_bar0_bytes >= kRegVfnBar1Block + 4u) &&
                              ((m_live_mmio.read32(kRegVfnBar1Block) & 0x80000000u) != 0u);
    if (!bar1_virtual && bar1_phys != 0u && raw_bar1_sz >= 0x02000000ULL) {
        const usize map_sz = as<usize>((raw_bar1_sz > 0x04000000ULL) ? 0x04000000ULL : raw_bar1_sz);
        auto vr = mmu_map_wc(bar1_phys, map_sz);
        if (vr.is_ok()) {
            m_mapped_bar1 = static_cast<u8*>(vr.value());
            m_mapped_bar1_bytes = map_sz;
            vram = MutByteRef(m_mapped_bar1, map_sz);
        }
    }

    NvidiaDisplayInitOptions eff_opts = opts;
    eff_opts.require_active_head = true;
    const Error e = init_mmio(pages, m_live_mmio, vram, bar1_phys, dev.device_id, eff_opts);
    if (e.is_err()) {
        shutdown();
    }
    return e;
#else
    keel::discard(pages);
    keel::discard(bus);
    keel::discard(dev);
    keel::discard(opts);
    return Error{ErrorCode::NotSupported, 0};
#endif
}

void NvidiaDisplayDevice::shutdown() noexcept {
    if (m_mmio && m_initialized && m_cursor_enabled) {
        commit_core_cursor_locked(false);
    }

    m_cursor_dma.reset();
    m_cursor_ref = {};
    m_cursor_phys = 0u;
    m_cursor_gpu_addr = 0u;
    m_cursor_hot_x = 0u;
    m_cursor_hot_y = 0u;
    m_cursor_x = 0u;
    m_cursor_y = 0u;
    m_cursor_uploaded = false;
    m_cursor_enabled = false;
    m_backlight_pct = 100u;

    for (u32 i = 0u; i < kMaxScanouts; ++i) {
        m_scanout_dma[i].reset();
        m_scanout_ref[i] = {};
        m_scanout_phys[i] = 0u;
        m_scanout_gpu_addr[i] = 0u;
    }
    m_scanout_count = 0u;
    m_active_buf = 0u;

    m_wndw_push_dma.reset();
    m_core_push_dma.reset();
    m_inst_dma.reset();
    m_core_put_dw = 0u;
    m_wndw_put_dw = 0u;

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
    m_live_mmio = {};
    m_mmio = nullptr;
    m_fb = {};
    m_info = {};
    m_head = 0u;
    m_window = 0u;
    m_sor = 0u;
    m_vram_total_bytes = 0u;
    m_chan_exceptions = 0u;
    m_using_vram_iso = false;
    m_bar1_virtual_vmm = false;
    m_initialized = false;
}

void NvidiaDisplayDevice::flush_vram_bar1_locked() noexcept {
    if (!m_mmio) return;
    dma_wmb();
    if (m_using_vram_iso) {
        m_mmio->write32(kRegPbusBar1Flush, 0x00000001u);
        for (u32 spin = 0u; spin < 200u; ++spin) {
            if ((m_mmio->read32(kRegPbusBar1Flush) & 0x00000002u) == 0u) break;
            m_mmio->udelay(5u);
        }
    }
}

void NvidiaDisplayDevice::check_and_ack_exceptions_locked() noexcept {
    if (!m_mmio) return;
    const u32 exc_oth = m_mmio->read32(kRegDispIntrExcOther);
    if ((exc_oth & 0x01u) != 0u) {
        ++m_chan_exceptions;
        m_mmio->write32(kRegDispFeExceptBase, 0x90000000u);
        m_mmio->write32(kRegDispIntrExcOther, 0x01u);
    }
    const u32 curs_bit = 0x00010000u << m_head;
    if ((exc_oth & curs_bit) != 0u) {
        ++m_chan_exceptions;
        m_mmio->write32(kRegDispIntrExcOther, curs_bit);
    }
    const u32 exc_win = m_mmio->read32(kRegDispIntrExcWin);
    if (exc_win != 0u) {
        ++m_chan_exceptions;
        for (u32 w = 0u; w < kMaxWindows; ++w) {
            if ((exc_win & (1u << w)) != 0u) {
                m_mmio->write32(kRegDispFeExceptBase + as<usize>(1u + w) * 12u, 0x90000000u);
            }
        }
        m_mmio->write32(kRegDispIntrExcWin, exc_win);
    }
}

void NvidiaDisplayDevice::wait_core_idle_and_committed_locked(bool wait_vsync_latch) noexcept {
    if (!m_mmio) return;
    for (u32 spin = 0u; spin < 2000u; ++spin) {
        const u32 get_dw = (m_mmio->read32(kRegCoreUserBase + kCoreGetOffset) >> 2) & 0x3FFu;
        const u32 st = m_mmio->read32(kRegDispCoreStat);
        if (st == 0u) {
            // Unseeded host mock MMIO: exit promptly after checking exceptions
            break;
        }
        if (get_dw == (m_core_put_dw & 0x3FFu) && (st & 0x001F0000u) == 0x000B0000u) {
            break;
        }
        m_mmio->udelay(25u);
    }
    if (wait_vsync_latch && m_mmio->read32(kRegDispCoreStat) != 0u) {
        const usize evt_reg = kRegDispEvtStatHeadTimingBase + as<usize>(m_head) * 4u;
        const u32 pre = m_mmio->read32(evt_reg);
        if ((pre & 0x06u) != 0u) m_mmio->write32(evt_reg, pre & 0x06u);
        const u32 start_line = m_mmio->read32(kRegHeadRgLineBase + as<usize>(m_head) * 0x800u) & 0xFFFFu;
        for (u32 spin = 0u; spin < 1000u; ++spin) {
            const u32 evt = m_mmio->read32(evt_reg);
            if ((evt & 0x06u) != 0u) {
                m_mmio->write32(evt_reg, evt & 0x06u);
                break;
            }
            const u32 cur_line = m_mmio->read32(kRegHeadRgLineBase + as<usize>(m_head) * 0x800u) & 0xFFFFu;
            if (cur_line < start_line) break;
            m_mmio->udelay(25u);
        }
    }
    check_and_ack_exceptions_locked();
}

void NvidiaDisplayDevice::wait_wndw_idle_locked() noexcept {
    if (!m_mmio) return;
    const usize user_base = kRegChanUserBase + as<usize>(m_window) * kChanUserStride;
    const usize stat_reg = kRegDispChanStatBase + as<usize>(m_window) * 4u;
    for (u32 spin = 0u; spin < 2000u; ++spin) {
        const u32 get_dw = (m_mmio->read32(user_base + kCoreGetOffset) >> 2) & 0x3FFu;
        const u32 st = m_mmio->read32(stat_reg);
        if (st == 0u) break;
        if (get_dw == (m_wndw_put_dw & 0x3FFu) && (st & 0x000F0000u) == 0x00040000u) {
            break;
        }
        m_mmio->udelay(25u);
    }
    check_and_ack_exceptions_locked();
}

void NvidiaDisplayDevice::disable_secondary_window_locked(u32 sec_wndw) noexcept {
    if (!m_mmio || !m_wndw_push_dma.is_valid() || sec_wndw >= kMaxWindows) return;
    const u32 chid = 1u + sec_wndw;
    quiesce_dmac_channel(*m_mmio, chid);
    mem_zero(m_wndw_push_dma.virt(), 128u);
    start_dmac_channel(*m_mmio, chid, m_wndw_push_dma.phys());

    u32* ring = reinterpret_cast<u32*>(m_wndw_push_dma.virt());
    u32 dw = 0u;
    ring[dw++] = encode_inc_method_hdr(kWndwMthdSetCtxDmaSemaphore, 2u);
    ring[dw++] = 0u; // SEMAPHORE = 0
    ring[dw++] = 0u; // NOTIFIER = 0
    ring[dw++] = encode_inc_method_hdr(kWndwMthdSetCtxDmaIlut, 1u);
    ring[dw++] = 0u;
    ring[dw++] = encode_inc_method_hdr(kWndwMthdSetCtxDmaTmoLut, 1u);
    ring[dw++] = 0u;
    if (m_info.arch != NvidiaArch::Turing) {
        ring[dw++] = encode_inc_method_hdr(kWndwMthdSetCtxDmaAcqSem, 1u);
        ring[dw++] = 0u;
    }
    ring[dw++] = encode_inc_method_hdr(kWndwMthdSetPresentControl, 1u);
    ring[dw++] = 0x00000010u; // IMMEDIATE
    ring[dw++] = encode_inc_method_hdr(kWndwMthdSetCtxDmaIso0, 1u);
    ring[dw++] = 0u;          // Detach ISO surface
    ring[dw++] = encode_inc_method_hdr(kWndwMthdSetInterlockFlags, 2u);
    ring[dw++] = 0u;
    ring[dw++] = 0u;
    ring[dw++] = encode_inc_method_hdr(kWndwMthdUpdate, 1u);
    ring[dw++] = 0x00000001u;

    dma_clean_cache_range(ring, as<usize>(dw) * sizeof(u32));
    const usize sec_user = kRegChanUserBase + as<usize>(sec_wndw) * kChanUserStride;
    m_mmio->write32(sec_user + kCorePutOffset, dw << 2);

    const usize stat_reg = kRegDispChanStatBase + as<usize>(sec_wndw) * 4u;
    for (u32 spin = 0u; spin < 400u; ++spin) {
        const u32 st = m_mmio->read32(stat_reg);
        const u32 get_dw = (m_mmio->read32(sec_user + kCoreGetOffset) >> 2) & 0x3FFu;
        if (st == 0u || (get_dw == dw && (st & 0x000F0000u) == 0x00040000u)) break;
        m_mmio->udelay(25u);
    }
    check_and_ack_exceptions_locked();
    quiesce_dmac_channel(*m_mmio, chid);
    mem_zero(ring, as<usize>(dw) * sizeof(u32));
}

void NvidiaDisplayDevice::push_core_mthd(u16 method_off, const u32* vals, u32 count) noexcept {
    if (!m_core_push_dma.is_valid() || count == 0u || !vals) return;
    u32* ring = reinterpret_cast<u32*>(m_core_push_dma.virt());
    if (m_core_put_dw + 1u + count >= kPushWrapThresholdDw) {
        for (u32 spin = 0u; spin < 100u; ++spin) {
            const u32 get_dw = (m_mmio->read32(kRegCoreUserBase + kCoreGetOffset) >> 2) & 0x3FFu;
            if (get_dw != 0u) break;
            m_mmio->udelay(5u);
        }
        ring[m_core_put_dw] = kDmaOpJump0;
        dma_clean_cache_range(ring, (as<usize>(m_core_put_dw) + 1u) * sizeof(u32));
        m_core_put_dw = 0u;
        m_mmio->write32(kRegCoreUserBase + kCorePutOffset, 0u);
    }
    ring[m_core_put_dw++] = encode_inc_method_hdr(method_off, count);
    for (u32 i = 0u; i < count; ++i) {
        ring[m_core_put_dw++] = vals[i];
    }
}

void NvidiaDisplayDevice::kick_core_locked() noexcept {
    if (!m_mmio || !m_core_push_dma.is_valid()) return;
    dma_clean_cache_range(m_core_push_dma.virt(), as<usize>(m_core_put_dw) * sizeof(u32));
    m_mmio->write32(kRegCoreUserBase + kCorePutOffset, (m_core_put_dw & 0x3FFu) << 2);
}

void NvidiaDisplayDevice::push_wndw_mthd(u16 method_off, const u32* vals, u32 count) noexcept {
    if (!m_wndw_push_dma.is_valid() || count == 0u || !vals) return;
    const usize user_base = kRegChanUserBase + as<usize>(m_window) * kChanUserStride;
    u32* ring = reinterpret_cast<u32*>(m_wndw_push_dma.virt());
    if (m_wndw_put_dw + 1u + count >= kPushWrapThresholdDw) {
        for (u32 spin = 0u; spin < 100u; ++spin) {
            const u32 get_dw = (m_mmio->read32(user_base + kCoreGetOffset) >> 2) & 0x3FFu;
            if (get_dw != 0u) break;
            m_mmio->udelay(5u);
        }
        ring[m_wndw_put_dw] = kDmaOpJump0;
        dma_clean_cache_range(ring, (as<usize>(m_wndw_put_dw) + 1u) * sizeof(u32));
        m_wndw_put_dw = 0u;
        m_mmio->write32(user_base + kCorePutOffset, 0u);
    }
    ring[m_wndw_put_dw++] = encode_inc_method_hdr(method_off, count);
    for (u32 i = 0u; i < count; ++i) {
        ring[m_wndw_put_dw++] = vals[i];
    }
}

void NvidiaDisplayDevice::kick_wndw_locked() noexcept {
    if (!m_mmio || !m_wndw_push_dma.is_valid()) return;
    const usize user_base = kRegChanUserBase + as<usize>(m_window) * kChanUserStride;
    dma_clean_cache_range(m_wndw_push_dma.virt(), as<usize>(m_wndw_put_dw) * sizeof(u32));
    m_mmio->write32(user_base + kCorePutOffset, (m_wndw_put_dw & 0x3FFu) << 2);
}

void NvidiaDisplayDevice::commit_core_cursor_locked(bool enable) noexcept {
    if (!m_mmio) return;
    const u16 h_off = as<u16>(m_head * 0x400u);
    if (enable && m_cursor_uploaded && m_cursor_phys != 0u) {
        const u32 handle = kCoreIsoDmaHandle;
        const u32 offset_256 = as<u32>(m_cursor_gpu_addr >> 8);
        // ENABLE (1<<31) | HOT_SPOT_Y [27:20] | HOT_SPOT_X [19:12] | SIZE_W64_H64 (1<<8) | A8R8G8B8 (0xCF)
        const u32 ctl = (1u << 31) |
                        ((m_cursor_hot_y & 0x3Fu) << 20) |
                        ((m_cursor_hot_x & 0x3Fu) << 12) |
                        (1u << 8) |
                        kNvFormatA8R8G8B8;
        // K1=0xFF | CURSOR_COLOR_FACTOR=K1_TIMES_SRC (5<<8) | VIEWPORT_COLOR_FACTOR=NEG_K1_TIMES_SRC (7<<12) | BLEND
        const u32 comp = 0xFFu | (5u << 8) | (7u << 12);
        const u32 ctl_pair[2] = {ctl, comp};
        push_core_mthd(as<u16>(kCoreHeadSetCtxDmaCursor0Base + h_off), &handle, 1u);
        push_core_mthd(as<u16>(kCoreHeadSetOffsetCursor0Base + h_off), &offset_256, 1u);
        push_core_mthd(as<u16>(kCoreHeadSetControlCursorBase + h_off), ctl_pair, 2u);
        m_cursor_enabled = true;
    } else {
        const u32 zero = 0u;
        const u32 ctl_off = kNvFormatA8R8G8B8;
        push_core_mthd(as<u16>(kCoreHeadSetControlCursorBase + h_off), &ctl_off, 1u);
        push_core_mthd(as<u16>(kCoreHeadSetCtxDmaCursor0Base + h_off), &zero, 1u);
        m_cursor_enabled = false;
    }
    const u32 interlocks[2] = {0u, 0u};
    const u32 upd = 0x00000001u;
    push_core_mthd(kCoreMthdSetInterlockFlags, interlocks, 2u);
    push_core_mthd(kCoreMthdUpdate, &upd, 1u);
    kick_core_locked();
    check_and_ack_exceptions_locked();
}

void NvidiaDisplayDevice::update_cursor_pio_locked(u32 x, u32 y) noexcept {
    if (!m_mmio) return;
    const u32 chid = kCursorBaseChid + m_head;
    const usize curs_user = kRegChanUserBase + as<usize>(chid - 1u) * kChanUserStride;
    for (u32 spin = 0u; spin < 50u; ++spin) {
        const u32 free_cnt = m_mmio->read32(curs_user + kCursPioFree) & 0x3Fu;
        if (free_cnt == 0u || free_cnt >= 2u) break;
        m_mmio->udelay(2u);
    }
    const u32 pos = ((y & 0xFFFFu) << 16) | (x & 0xFFFFu);
    m_mmio->write32(curs_user + kCursPioSetPointOut0, pos);
    m_mmio->write32(curs_user + kCursPioUpdate, 0x00000001u);
}

Error NvidiaDisplayDevice::wait_vblank() noexcept {
    if (!m_initialized || !m_mmio) return Error{ErrorCode::InvalidArgument, 0};
    const usize evt_reg = kRegDispEvtStatHeadTimingBase + as<usize>(m_head) * 4u;
    const usize rg_scan_reg = kRegCoreUserBase + kCoreGetRgScanLineBase + as<usize>(m_head) * 4u;
    const usize rg_line_reg = kRegHeadRgLineBase + as<usize>(m_head) * 0x800u;

    // Clear stale VBLANK (bit 2) / LAST_DATA (bit 1) latches before polling.
    const u32 pre = m_mmio->read32(evt_reg);
    if ((pre & 0x06u) != 0u) {
        m_mmio->write32(evt_reg, pre & 0x06u);
    }
    u32 prev_line = m_mmio->read32(rg_line_reg) & 0xFFFFu;
    bool saw_active = (m_mmio->read32(rg_scan_reg) & (1u << 16)) == 0u;

    for (u32 spin = 0u; spin < 2000u; ++spin) {
        const u32 evt = m_mmio->read32(evt_reg);
        if ((evt & 0x06u) != 0u) {
            m_mmio->write32(evt_reg, evt & 0x06u);
            return Error::ok();
        }
        const u32 scan = m_mmio->read32(rg_scan_reg);
        if ((scan & (1u << 16)) != 0u) {
            if (saw_active) return Error::ok();
        } else {
            saw_active = true;
        }
        const u32 cur_line = m_mmio->read32(rg_line_reg) & 0xFFFFu;
        if (cur_line < prev_line) {
            return Error::ok();
        }
        prev_line = cur_line;
        m_mmio->udelay(25u);
    }
    return Error::ok();
}

Error NvidiaDisplayDevice::flip_scanout(u32 buffer_index, bool wait_vsync) noexcept {
    {
        LockGuard<Mutex> lk(m_display_mu);
        if (!m_initialized || !m_mmio || buffer_index >= m_scanout_count) {
            return Error{ErrorCode::InvalidArgument, 0};
        }

        if (m_using_vram_iso) {
            flush_vram_bar1_locked();
        } else {
            const auto& ref = m_scanout_ref[buffer_index];
            dma_clean_cache_range(ref.data(), ref.size());
        }

        const u32 present_ctl = wait_vsync ? 0x00000001u : 0x00000010u; // NON_TEARING interval=1 vs IMMEDIATE
        const u32 surf_off = as<u32>(m_scanout_gpu_addr[buffer_index] >> 8);
        const u32 interlocks[2] = {0u, 0u};
        const u32 upd = 0x00000001u;

        push_wndw_mthd(kWndwMthdSetPresentControl, &present_ctl, 1u);
        push_wndw_mthd(kWndwMthdSetOffset0, &surf_off, 1u);
        push_wndw_mthd(kWndwMthdSetInterlockFlags, interlocks, 2u);
        push_wndw_mthd(kWndwMthdUpdate, &upd, 1u);
        kick_wndw_locked();
        check_and_ack_exceptions_locked();

        m_active_buf = buffer_index;
        m_fb.phys_base = m_scanout_phys[buffer_index];
    }

    if (wait_vsync) {
        keel::discard(wait_vblank());
    }
    return Error::ok();
}

Error NvidiaDisplayDevice::flip_next_buffer(bool wait_vsync) noexcept {
    return flip_scanout(back_scanout_index(), wait_vsync);
}

Error NvidiaDisplayDevice::present_flip(u64 fb_phys, u32) noexcept {
    if (!m_initialized || !m_mmio) return Error{ErrorCode::InvalidArgument, 0};
    for (u32 i = 0u; i < m_scanout_count; ++i) {
        if (m_scanout_phys[i] == fb_phys || m_scanout_gpu_addr[i] == fb_phys) {
            return flip_scanout(i, true);
        }
    }
    return flip_next_buffer(true);
}

void NvidiaDisplayDevice::display_flush_rect(u32 x, u32 y, u32 w, u32 h) noexcept {
    LockGuard<Mutex> lk(m_display_mu);
    if (!m_initialized || m_scanout_count == 0u || w == 0u || h == 0u) return;
    if (m_scanout_count >= 2u) {
        const u32 back = back_scanout_index();
        if (back != m_active_buf) {
            const auto& src = m_scanout_ref[back];
            copy_dirty_rect_bgra32(m_scanout_ref[m_active_buf],
                                   ByteRef(src.data(), src.size()),
                                   m_fb.width, m_fb.height, m_fb.pitch_bytes,
                                   x, y, w, h);
            flush_vram_bar1_locked();
        }
    }
}

void NvidiaDisplayDevice::display_flush_full() noexcept {
    if (m_initialized && m_scanout_count >= 2u) {
        keel::discard(flip_scanout(back_scanout_index(), true));
    }
}

void NvidiaDisplayDevice::display_set_cursor_image(const u32* bgra64x64,
                                                   u32 hot_x,
                                                   u32 hot_y,
                                                   u32 x,
                                                   u32 y,
                                                   bool visible) noexcept {
    LockGuard<Mutex> lk(m_display_mu);
    if (!m_initialized || !m_mmio || m_cursor_ref.empty()) return;
    if (bgra64x64) {
        constexpr usize kBytes = as<usize>(kCursorSize) * as<usize>(kCursorSize) * 4u;
        mem_copy(m_cursor_ref.data(), bgra64x64, kBytes);
        if (m_using_vram_iso) {
            flush_vram_bar1_locked();
        } else {
            dma_clean_cache_range(m_cursor_ref.data(), kBytes);
        }
        m_cursor_uploaded = true;
    }
    m_cursor_hot_x = (hot_x < kCursorSize) ? hot_x : 0u;
    m_cursor_hot_y = (hot_y < kCursorSize) ? hot_y : 0u;
    m_cursor_x = x;
    m_cursor_y = y;

    const bool want_enable = visible && m_cursor_uploaded;
    commit_core_cursor_locked(want_enable);
    if (want_enable) {
        update_cursor_pio_locked(x, y);
    }
}

void NvidiaDisplayDevice::display_move_cursor(u32 x, u32 y, bool visible) noexcept {
    LockGuard<Mutex> lk(m_display_mu);
    if (!m_initialized || !m_mmio || m_cursor_phys == 0u) return;
    m_cursor_x = x;
    m_cursor_y = y;
    const bool want_enable = visible && m_cursor_uploaded;
    if (want_enable != m_cursor_enabled) {
        commit_core_cursor_locked(want_enable);
    }
    if (want_enable) {
        update_cursor_pio_locked(x, y);
    }
}

Error NvidiaDisplayDevice::display_set_backlight_percent(u8 percent) noexcept {
    LockGuard<Mutex> lk(m_display_mu);
    if (!m_initialized || !m_mmio) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const u8 clamped = (percent < 1u) ? 1u : ((percent > 100u) ? 100u : percent);
    const usize soff = as<usize>(m_sor) * 0x800u;
    const u32 div = m_mmio->read32(kRegSorPwmDivBase + soff) & 0x7FFFu;
    if (div == 0u) {
        return Error{ErrorCode::NotSupported, 0};
    }
    const u32 duty = as<u32>((as<u64>(div) * as<u64>(clamped)) / 100ULL);
    const u32 eff_duty = (duty == 0u) ? 1u : ((duty > div) ? div : duty);
    m_mmio->write32(kRegSorPwmCtlBase + soff, 0x80000000u | (eff_duty & 0x7FFFu));
    m_backlight_pct = clamped;
    return Error::ok();
}

} // namespace cmdeck
