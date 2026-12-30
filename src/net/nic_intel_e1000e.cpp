#include "cmdeck/drivers/nic_drivers.h"
#include "cmdeck/kernel/arch.h"
#include "cmdeck/kernel/cpu.h"
#include "cmdeck/kernel/irq.h"
#include "cmdeck/kernel/mmu.h"
#include "keel/format.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

bool is_intel_e1000e_pci_id(u16 vendor_id, u16 device_id) noexcept {
    if (vendor_id != 0x8086u) return false;
    switch (device_id) {
    case 0x10D3u: // 82574L (also QEMU -device e1000e)
    case 0x153Au: case 0x153Bu: // I217-LM/V
    case 0x1559u: case 0x155Au: // I218-V/LM
    case 0x15A0u: case 0x15A1u: case 0x15A2u: case 0x15A3u: // I218-LM/V (2/3)
    case 0x156Fu: case 0x1570u: // I219-LM/V (1)
    case 0x15B7u: case 0x15B8u: case 0x15B9u: case 0x15BBu: case 0x15BCu: case 0x15BDu: case 0x15BEu: // I219 (2-5)
    case 0x15D6u: case 0x15D7u: case 0x15D8u: case 0x15E1u: case 0x15E2u: case 0x15E3u: // I219 (3-6)
    case 0x0D4Cu: case 0x0D4Du: case 0x0D4Eu: case 0x0D4Fu: case 0x0D53u: case 0x0D55u: // I219 (10-14)
    case 0x15F4u: case 0x15F5u: // I219 (15)
    case 0x15F9u: case 0x15FAu: // I219-LM/V (14 - Tiger Lake-H HM570)
    case 0x15FBu: case 0x15FCu: // I219-LM/V (13 - Tiger Lake-LP)
    case 0x0DC5u: case 0x0DC6u: case 0x0DC7u: case 0x0DC8u: // I219 (16-19)
    case 0x1A1Cu: case 0x1A1Du: case 0x1A1Eu: case 0x1A1Fu: // I219 (16-17)
    case 0x550Au: case 0x550Bu: case 0x550Cu: case 0x550Du: case 0x550Eu: case 0x550Fu: // I219 (20-22)
    case 0x57A0u: case 0x57A1u: // I219 (23-24)
        return true;
    default:
        return false;
    }
}

u32 intel_e1000e_max_mtu_for_device(u16 device_id) noexcept {
    // Per Intel I218 datasheet, I218-V consumer SKUs hardware-limit frames to standard Ethernet MTU 1500.
    switch (device_id) {
    case 0x1559u: // I218-V
    case 0x15A1u: // I218-V (2)
    case 0x15A3u: // I218-V (3)
        return kDefaultEthernetMtu;
    default:
        return kJumboEthernetMtu;
    }
}

bool is_intel_e1000e_pch_device(u16 device_id) noexcept {
    return device_id != 0x10D3u && device_id != 0u;
}

namespace {

// Descriptor layout (4 KiB pages):
//   Pages 0..3: up to 1024 x 16B RX descriptors (16 KiB)
//   Page  4:    up to 256  x 16B TX descriptors (4 KiB)
//   Page  5+:   RX 16 KiB buffers followed by TX 16 KiB buffers
constexpr usize kDescPages = 5u;
constexpr usize kRxDescOff = 0u;
constexpr usize kTxDescOff = 4u * kPageSize;
constexpr usize kRxBufsOff = kDescPages * kPageSize;

constexpr usize kRegCtrl = 0x0000u;
constexpr usize kRegStatus = 0x0008u;
constexpr usize kRegCtrlExt = 0x0018u;
constexpr usize kRegMdic = 0x0020u;
constexpr usize kRegFcal = 0x0028u;
constexpr usize kRegFcah = 0x002Cu;
constexpr usize kRegFct = 0x0030u;
constexpr usize kRegIcr = 0x00C0u;
constexpr usize kRegItr = 0x00C4u;
constexpr usize kRegIms = 0x00D0u;
constexpr usize kRegImc = 0x00D8u;
constexpr usize kRegIvar = 0x00E4u;
constexpr usize kRegEitr0 = 0x00E8u;
constexpr usize kRegRctl = 0x0100u;
constexpr usize kRegFcttv = 0x0170u;
constexpr usize kRegTctl = 0x0400u;
constexpr usize kRegTipg = 0x0410u;
constexpr usize kRegEeer = 0x0E30u;
constexpr usize kRegIpcnfg = 0x0E38u;
constexpr usize kRegExtcnfCtrl = 0x0F00u;
constexpr usize kRegPba = 0x1000u;
constexpr usize kRegErt = 0x2008u;
constexpr usize kRegFcrtl = 0x2160u;
constexpr usize kRegFcrth = 0x2168u;
constexpr usize kRegRdbal = 0x2800u;
constexpr usize kRegRdbah = 0x2804u;
constexpr usize kRegRdlen = 0x2808u;
constexpr usize kRegRdh = 0x2810u;
constexpr usize kRegRdt = 0x2818u;
constexpr usize kRegRdtr = 0x2820u;
constexpr usize kRegRxdctl = 0x2828u;
constexpr usize kRegRadv = 0x282Cu;
constexpr usize kRegTdbal = 0x3800u;
constexpr usize kRegTdbah = 0x3804u;
constexpr usize kRegTdlen = 0x3808u;
constexpr usize kRegTdh = 0x3810u;
constexpr usize kRegTdt = 0x3818u;
constexpr usize kRegTidv = 0x3820u;
constexpr usize kRegTxdctl = 0x3828u;
constexpr usize kRegTadv = 0x382Cu;
constexpr usize kRegCrcerrs = 0x4000u;
constexpr usize kRegMpc = 0x4010u;
constexpr usize kRegRxcsum = 0x5000u;
constexpr usize kRegRfctl = 0x5008u;
constexpr usize kRegMta = 0x5200u;
constexpr usize kRegRal0 = 0x5400u;
constexpr usize kRegRah0 = 0x5404u;

// RXT0(7) | RXO(6) | RXDMT0(4) | RxQ0_MSIX(20)
constexpr u32 kE1000eImsRxMask = (1u << 7) | (1u << 6) | (1u << 4) | (1u << 20);

struct E1000eRxDesc {
    u64 addr;
    u16 length;
    u16 checksum;
    u8 status;
    u8 errors;
    u16 special;
};
static_assert(sizeof(E1000eRxDesc) == 16u, "E1000eRxDesc must be 16 bytes");

struct E1000eTxDesc {
    u64 addr;
    u16 length;
    u8 cso;
    u8 cmd;
    u8 status;
    u8 css;
    u16 special;
};
static_assert(sizeof(E1000eTxDesc) == 16u, "E1000eTxDesc must be 16 bytes");

[[nodiscard]] Result<DmaBuffer> alloc_e1000e_dma(PageBitmapAllocator& pages, usize page_count) noexcept {
    // e1000e supports full 64-bit DMA descriptors & packet buffers (RDBAH/TDBAH).
    auto r64 = DmaBuffer::alloc(pages, page_count, 1u, 0u);
    if (r64.is_ok()) return r64;
#if defined(KEEL_FREESTANDING)
    return DmaBuffer::alloc(pages, page_count, 1u, 0xFFFFFFFFULL);
#else
    return r64;
#endif
}

[[nodiscard]] bool mdio_read_reg(GpuMmioIo& mmio, u8 phy_addr, u8 reg_addr, u16& out_val) noexcept {
    const u32 cmd = (as<u32>(reg_addr & 0x1Fu) << 16) |
                    (as<u32>(phy_addr & 0x1Fu) << 21) |
                    (2u << 26); // OP = Read
    mmio.write32(kRegMdic, cmd);
    for (u32 i = 0u; i < 64u; ++i) {
        const u32 v = mmio.read32(kRegMdic);
        if ((v & (1u << 30)) != 0u) return false; // Error bit
        if ((v & (1u << 28)) != 0u) {             // Ready bit
            out_val = as<u16>(v & 0xFFFFu);
            return true;
        }
        mmio.udelay(10u);
    }
    return false;
}

[[nodiscard]] bool mdio_write_reg(GpuMmioIo& mmio, u8 phy_addr, u8 reg_addr, u16 val) noexcept {
    const u32 cmd = as<u32>(val) |
                    (as<u32>(reg_addr & 0x1Fu) << 16) |
                    (as<u32>(phy_addr & 0x1Fu) << 21) |
                    (1u << 26); // OP = Write
    mmio.write32(kRegMdic, cmd);
    for (u32 i = 0u; i < 64u; ++i) {
        const u32 v = mmio.read32(kRegMdic);
        if ((v & (1u << 30)) != 0u) return false;
        if ((v & (1u << 28)) != 0u) return true;
        mmio.udelay(10u);
    }
    return false;
}

} // namespace

void IntelE1000eDevice::msi_isr_thunk(u32 /*irq_num*/, void* ctx) noexcept {
    if (auto* self = static_cast<IntelE1000eDevice*>(ctx)) {
        self->handle_rx_irq();
    }
}

void IntelE1000eDevice::handle_rx_irq() noexcept {
    if (m_mmio) {
        m_mmio->write32(kRegImc, 0xFFFFFFFFu);
        keel::discard(m_mmio->read32(kRegIcr));
    }
    m_irq_count.fetch_add(1u, MemoryOrder::Relaxed);
    NetRxWakeFn wake = nullptr;
    void* ctx = nullptr;
    {
        IrqSpinLockGuard lk(m_irq_cb_lock);
        wake = m_wake_fn;
        ctx = m_wake_ctx;
    }
    if (wake) {
        wake(ctx);
    }
}

void IntelE1000eDevice::set_rx_wake_callback(NetRxWakeFn fn, void* ctx) noexcept {
    IrqSpinLockGuard lk(m_irq_cb_lock);
    m_wake_fn = fn;
    m_wake_ctx = ctx;
}

void IntelE1000eDevice::arm_rx_irq() noexcept {
    if (!m_irq_enabled.load(MemoryOrder::Acquire)) return;
    bool pending = false;
    {
        LockGuard<Mutex> lk(m_rx_mu);
        if (!m_initialized || !m_mmio || !m_dma.is_valid()) return;
        // Linux NAPI ordering: unmask IMS -> flush MMIO & dma_mb() -> re-check DD bit.
        m_mmio->write32(kRegIms, kE1000eImsRxMask);
        keel::discard(m_mmio->read32(kRegStatus));
        dma_mb();
        const auto* rx = reinterpret_cast<const E1000eRxDesc*>(m_dma.virt() + kRxDescOff);
        const u8 st = *static_cast<const volatile u8*>(&rx[m_rx_cur].status);
        if ((st & 0x01u) != 0u) {
            m_mmio->write32(kRegImc, 0xFFFFFFFFu);
            keel::discard(m_mmio->read32(kRegIcr));
            pending = true;
        }
    }
    if (pending) {
        NetRxWakeFn wake = nullptr;
        void* ctx = nullptr;
        {
            IrqSpinLockGuard lk(m_irq_cb_lock);
            wake = m_wake_fn;
            ctx = m_wake_ctx;
        }
        if (wake) wake(ctx);
    }
}

bool IntelE1000eDevice::acquire_swflag() noexcept {
    if (!m_mmio) return false;
    for (u32 i = 0u; i < 100u; ++i) {
        const u32 v = m_mmio->read32(kRegExtcnfCtrl);
        m_mmio->write32(kRegExtcnfCtrl, v | (1u << 5));
        if ((m_mmio->read32(kRegExtcnfCtrl) & (1u << 5)) != 0u) {
            return true;
        }
        m_mmio->udelay(100u);
    }
    return false;
}

void IntelE1000eDevice::release_swflag() noexcept {
    if (!m_mmio) return;
    const u32 v = m_mmio->read32(kRegExtcnfCtrl);
    m_mmio->write32(kRegExtcnfCtrl, v & ~(1u << 5));
}

bool IntelE1000eDevice::is_link_up() const noexcept {
    if (!m_initialized || !m_mmio) return false;
    return (m_mmio->read32(kRegStatus) & 0x02u) != 0u;
}

void IntelE1000eDevice::append_diag(FixedString<64>& out) const noexcept {
    char buf[56]{};
    const u64 rx = m_rx_packets.load(MemoryOrder::Relaxed);
    const u64 tx = m_tx_packets.load(MemoryOrder::Relaxed);
    const u64 ov = m_rx_fifo_overruns.load(MemoryOrder::Relaxed);
    const usize n = format_buf(buf, sizeof(buf), " mtu:{} r:{} t:{} d:{}", m_mtu, rx, tx, ov);
    out.append(StringRef(buf, n));
}

NetDeviceStats IntelE1000eDevice::stats() const noexcept {
    NetDeviceStats s{};
    s.rx_packets = m_rx_packets.load(MemoryOrder::Relaxed);
    s.tx_packets = m_tx_packets.load(MemoryOrder::Relaxed);
    s.rx_bytes = m_rx_bytes.load(MemoryOrder::Relaxed);
    s.tx_bytes = m_tx_bytes.load(MemoryOrder::Relaxed);
    s.rx_fifo_overruns = m_rx_fifo_overruns.load(MemoryOrder::Relaxed);
    s.rx_crc_errors = m_rx_crc_errors.load(MemoryOrder::Relaxed);
    s.irq_count = m_irq_count.load(MemoryOrder::Relaxed);
    return s;
}

void IntelE1000eDevice::disable_eee_and_setup_flow_ctrl() noexcept {
    if (!m_mmio) return;
    // Clear MAC EEE LPI & advertisement bits (IPCNFG / EEER).
    m_mmio->write32(kRegIpcnfg, m_mmio->read32(kRegIpcnfg) & ~((1u << 2) | (1u << 3)));
    m_mmio->write32(kRegEeer, m_mmio->read32(kRegEeer) & ~((1u << 16) | (1u << 17)));

    // Clear PHY IEEE 802.3az EEE Advertisement (Clause 22 MMD 7, reg 60 = 0) across PHY addr 1 / 2.
    for (u8 phy : {u8{2u}, u8{1u}}) {
        if (!mdio_write_reg(*m_mmio, phy, 13u, 0x0007u)) continue;
        if (!mdio_write_reg(*m_mmio, phy, 14u, 0x003Cu)) continue;
        if (!mdio_write_reg(*m_mmio, phy, 13u, 0x4007u)) continue;
        u16 prev_adv = 0u;
        if (mdio_read_reg(*m_mmio, phy, 14u, prev_adv) && prev_adv != 0u) {
            keel::discard(mdio_write_reg(*m_mmio, phy, 13u, 0x0007u));
            keel::discard(mdio_write_reg(*m_mmio, phy, 14u, 0x003Cu));
            keel::discard(mdio_write_reg(*m_mmio, phy, 13u, 0x4007u));
            keel::discard(mdio_write_reg(*m_mmio, phy, 14u, 0x0000u));
            u16 bmcr = 0u;
            if (mdio_read_reg(*m_mmio, phy, 0u, bmcr)) {
                keel::discard(mdio_write_reg(*m_mmio, phy, 0u, as<u16>(bmcr | 0x1200u)));
            }
        }
        break;
    }

    // Configure IEEE 802.3x PAUSE flow control watermarks.
    m_mmio->write32(kRegFcal, 0x00C28001u);
    m_mmio->write32(kRegFcah, 0x00000100u);
    m_mmio->write32(kRegFct, 0x00008808u);
    m_mmio->write32(kRegFcttv, 0x0000FFFFu);
    m_mmio->write32(kRegFcrtl, 0x00002000u | (1u << 31));
    m_mmio->write32(kRegFcrth, 0x00004000u);
}

void IntelE1000eDevice::apply_rx_config_locked() noexcept {
    if (!m_mmio) return;

    // Tune Packet Buffer Allocation (PBA) & Early Receive Threshold for Jumbo Frames.
    if (m_is_pch) {
        if (m_mtu > kDefaultEthernetMtu) {
            m_mmio->write32(kRegPba, 0x000E0012u); // 14 KiB RX / 18 KiB TX on PCH LAN
            m_mmio->write32(kRegErt, 0x00000400u);
        } else {
            m_mmio->write32(kRegPba, 0x0010000Au);
        }
    } else {
        m_mmio->write32(kRegPba, 0x00140014u); // 20 KiB RX / 20 KiB TX on 82574L (40 KiB SRAM)
    }

    // Intel PCH (I217/I218/I219) silicon errata: integrated RX checksum parser corrupts status
    // on frames > 1500 MTU. Automatically disable HW RXCSUM on PCH when Jumbo MTU is active!
    m_hw_rx_csum = !(m_is_pch && m_mtu > kDefaultEthernetMtu);
    m_mmio->write32(kRegRxcsum, m_hw_rx_csum ? ((1u << 8) | (1u << 9)) : 0u);

    // RCTL: EN(1<<1) | BAM(1<<15) | BSIZE=01b(1<<16) | BSEX(1<<25) | SECRC(1<<26) -> 16 KiB buffer
    u32 rctl = (1u << 1) | (1u << 15) | (1u << 16) | (1u << 25) | (1u << 26);
    if (m_mtu > kDefaultEthernetMtu) {
        rctl |= (1u << 5); // LPE (Long Packet Enable)
    }
    if (m_all_multi) {
        rctl |= (1u << 4); // MPE
    }
    m_mmio->write32(kRegRctl, rctl);
}

Error IntelE1000eDevice::set_mtu(u32 new_mtu) noexcept {
    if (new_mtu < kMinEthernetMtu || new_mtu > m_max_mtu) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    LockGuard<Mutex> tlk(m_tx_mu);
    LockGuard<Mutex> rlk(m_rx_mu);
    m_mtu = new_mtu;
    if (m_initialized && m_mmio) {
        const bool got_sw = acquire_swflag();
        apply_rx_config_locked();
        if (got_sw) release_swflag();
    }
    return Error::ok();
}

Error IntelE1000eDevice::set_all_multicast(bool enabled) noexcept {
    LockGuard<Mutex> rlk(m_rx_mu);
    m_all_multi = enabled;
    if (m_initialized && m_mmio) {
        apply_rx_config_locked();
    }
    return Error::ok();
}

Error IntelE1000eDevice::init_mmio(PageBitmapAllocator& pages, GpuMmioIo& mmio, u16 device_id) noexcept {
    if (&mmio != &m_live_mmio) {
        shutdown();
    }
    m_mmio = &mmio;
    m_device_id = device_id;
    m_max_mtu = intel_e1000e_max_mtu_for_device(device_id);
    m_is_pch = is_intel_e1000e_pch_device(device_id);
    if (m_mtu > m_max_mtu) {
        m_mtu = m_max_mtu;
    }

    // Tiered 16 KiB-per-slot DMA ring allocation (1024/256 -> 256/64 -> 64/32).
    struct RingTier { usize rx; usize tx; };
    static constexpr RingTier kTiers[3] = {
        {kMaxRxDescCount, kMaxTxDescCount},
        {256u, 64u},
        {64u, 32u},
    };
    constexpr usize kPagesPerSlot = kSlotBytes / kPageSize; // 4 pages (16 KiB)
    bool got_dma = false;
    for (const RingTier& tier : kTiers) {
        const usize need_pages = kDescPages + (tier.rx + tier.tx) * kPagesPerSlot;
        auto dma_r = alloc_e1000e_dma(pages, need_pages);
        if (dma_r.is_ok()) {
            m_dma = keel::move(dma_r.value());
            m_rx_ring_count = tier.rx;
            m_tx_ring_count = tier.tx;
            m_tx_bufs_off = kRxBufsOff + tier.rx * kSlotBytes;
            got_dma = true;
            break;
        }
    }
    if (!got_dma) {
        shutdown();
        return Error{ErrorCode::OutOfRange, 0};
    }
    mem_zero(m_dma.virt(), kDescPages * kPageSize);

    // Preserve UEFI/PXE/ME MAC before CTRL.RST flushes stale UEFI RDH/TDH descriptor prefetch caches.
    const u32 saved_ral = mmio.read32(kRegRal0);
    const u32 saved_rah = mmio.read32(kRegRah0);

    bool got_sw = acquire_swflag();
    mmio.write32(kRegImc, 0xFFFFFFFFu);
    mmio.write32(kRegRctl, 0u);
    mmio.write32(kRegTctl, 0u);
    keel::discard(mmio.read32(kRegStatus));
    if (got_sw) {
        release_swflag();
        got_sw = false;
    }

    mmio.write32(kRegCtrl, mmio.read32(kRegCtrl) | (1u << 26)); // CTRL.RST
    mmio.udelay(1000u);
    for (u32 i = 0u; i < 500u; ++i) {
        if ((mmio.read32(kRegCtrl) & (1u << 26)) == 0u) break;
        mmio.udelay(20u);
    }
    if ((mmio.read32(kRegCtrl) & (1u << 26)) != 0u) {
        mmio.write32(kRegCtrl, mmio.read32(kRegCtrl) & ~(1u << 26));
    }

    got_sw = acquire_swflag();
    mmio.write32(kRegImc, 0xFFFFFFFFu);
    keel::discard(mmio.read32(kRegIcr));
    mmio.write32(kRegRctl, 0u);
    mmio.write32(kRegTctl, 0u);
    mmio.write32(kRegRfctl, 0u);

    // Zero all interrupt throttling / packet delay timers (ITR, EITR0..4, RDTR, RADV, TIDV, TADV).
    mmio.write32(kRegItr, 0u);
    for (usize vi = 0u; vi < 5u; ++vi) {
        mmio.write32(kRegEitr0 + vi * 4u, 0u);
    }
    mmio.write32(kRegRdtr, 0u);
    mmio.write32(kRegRadv, 0u);
    mmio.write32(kRegTidv, 0u);
    mmio.write32(kRegTadv, 0u);

    disable_eee_and_setup_flow_ctrl();

    // Read MAC from RAL0/RAH0 (falling back to pre-reset UEFI/PXE/ME MAC if needed).
    u32 ral = mmio.read32(kRegRal0);
    u32 rah = mmio.read32(kRegRah0);
    if (ral == 0u && (rah & 0xFFFFu) == 0u) {
        ral = saved_ral;
        rah = saved_rah;
    }
    m_mac[0] = as<u8>(ral & 0xFFu);
    m_mac[1] = as<u8>((ral >> 8) & 0xFFu);
    m_mac[2] = as<u8>((ral >> 16) & 0xFFu);
    m_mac[3] = as<u8>((ral >> 24) & 0xFFu);
    m_mac[4] = as<u8>(rah & 0xFFu);
    m_mac[5] = as<u8>((rah >> 8) & 0xFFu);

    if (m_mac[0] == 0u && m_mac[1] == 0u && m_mac[2] == 0u && m_mac[3] == 0u) {
        m_mac = MacAddr{0x02u, 0x4Bu, 0x45u, 0x45u, 0x10u, 0xD3u};
    }
    const u32 nral = as<u32>(m_mac[0]) | (as<u32>(m_mac[1]) << 8) |
                     (as<u32>(m_mac[2]) << 16) | (as<u32>(m_mac[3]) << 24);
    const u32 nrah = as<u32>(m_mac[4]) | (as<u32>(m_mac[5]) << 8) | (1u << 31);
    mmio.write32(kRegRal0, nral);
    mmio.write32(kRegRah0, nrah);
    for (usize i = 0u; i < 128u; ++i) {
        mmio.write32(kRegMta + i * 4u, 0xFFFFFFFFu);
    }

    auto* rx = reinterpret_cast<E1000eRxDesc*>(m_dma.virt() + kRxDescOff);
    auto* tx = reinterpret_cast<E1000eTxDesc*>(m_dma.virt() + kTxDescOff);
    for (usize i = 0u; i < m_rx_ring_count; ++i) {
        rx[i].addr = m_dma.phys() + as<u64>(kRxBufsOff + i * kSlotBytes);
        rx[i].status = 0u;
    }
    for (usize i = 0u; i < m_tx_ring_count; ++i) {
        tx[i].addr = m_dma.phys() + as<u64>(m_tx_bufs_off + i * kSlotBytes);
        tx[i].status = 0x01u; // DD
    }
    dma_wmb();

    const u64 rdb = m_dma.phys() + as<u64>(kRxDescOff);
    const u64 tdb = m_dma.phys() + as<u64>(kTxDescOff);
    mmio.write32(kRegRdbal, as<u32>(rdb & 0xFFFFFFFFULL));
    mmio.write32(kRegRdbah, as<u32>(rdb >> 32));
    mmio.write32(kRegRdlen, as<u32>(m_rx_ring_count * sizeof(E1000eRxDesc)));
    mmio.write32(kRegRdh, 0u);
    mmio.write32(kRegRxdctl, (1u << 24) | (1u << 16) | 1u); // GRAN | WTHRESH=1 | PTHRESH=1
    mmio.write32(kRegRdt, as<u32>(m_rx_ring_count - 1u));

    mmio.write32(kRegTdbal, as<u32>(tdb & 0xFFFFFFFFULL));
    mmio.write32(kRegTdbah, as<u32>(tdb >> 32));
    mmio.write32(kRegTdlen, as<u32>(m_tx_ring_count * sizeof(E1000eTxDesc)));
    mmio.write32(kRegTdh, 0u);
    mmio.write32(kRegTxdctl, (1u << 24) | (1u << 16) | 1u);
    mmio.write32(kRegTdt, 0u);
    mmio.write32(kRegTipg, 0x0060200Au);

    u32 ctrl = mmio.read32(kRegCtrl);
    ctrl |= (1u << 6) | (1u << 5) | (1u << 27) | (1u << 28); // SLU | ASDE | RFCE | TFCE
    ctrl &= ~((1u << 3) | (1u << 31));
    mmio.write32(kRegCtrl, ctrl);

    apply_rx_config_locked();
    mmio.write32(kRegTctl, (1u << 1) | (1u << 3) | (0x10u << 4) | (0x40u << 12));

    if (got_sw) release_swflag();

    m_rx_cur = 0u;
    m_tx_tail = 0u;
    m_rx_packets.store(0u, MemoryOrder::Relaxed);
    m_tx_packets.store(0u, MemoryOrder::Relaxed);
    m_rx_bytes.store(0u, MemoryOrder::Relaxed);
    m_tx_bytes.store(0u, MemoryOrder::Relaxed);
    m_rx_fifo_overruns.store(0u, MemoryOrder::Relaxed);
    m_rx_crc_errors.store(0u, MemoryOrder::Relaxed);
    m_irq_count.store(0u, MemoryOrder::Relaxed);
    m_initialized = true;
    return Error::ok();
}

#if defined(KEEL_FREESTANDING)
Error IntelE1000eDevice::init_pci(PageBitmapAllocator& pages, PcieBus& bus, const PcieDeviceInfo& dev) noexcept {
    shutdown();
    if (!is_intel_e1000e_pci_id(dev.vendor_id, dev.device_id)) {
        return Error{ErrorCode::NotFound, 0};
    }
    if (!dev.bars[0].is_mmio || dev.bars[0].phys_addr == 0u || dev.bars[0].size < 0x8000u) {
        return Error{ErrorCode::NotFound, 0};
    }
    const u8 pm_cap = bus.find_capability(dev.bdf, 0x01u);
    if (pm_cap != 0u) {
        const u16 pmcsr = bus.read_cfg16(dev.bdf, as<u16>(pm_cap + 4u));
        if ((pmcsr & 0x03u) != 0u) {
            bus.write_cfg16(dev.bdf, as<u16>(pm_cap + 4u), as<u16>(pmcsr & ~0x03u));
            sleep_us(10000u);
        }
    }
    const u8 exp_cap = bus.find_capability(dev.bdf, 0x10u);
    if (exp_cap != 0u) {
        const u16 dev_ctl = bus.read_cfg16(dev.bdf, as<u16>(exp_cap + 0x08u));
        bus.write_cfg16(dev.bdf, as<u16>(exp_cap + 0x08u), as<u16>(dev_ctl & ~u16{0x0800u}));
        const u16 lnk_ctl = bus.read_cfg16(dev.bdf, as<u16>(exp_cap + 0x10u));
        bus.write_cfg16(dev.bdf, as<u16>(exp_cap + 0x10u), as<u16>(lnk_ctl & ~u16{0x0103u}));
    }
    bus.enable_bus_master_mmio(dev.bdf);
    bus.write_cfg16(dev.bdf, 0x04u, as<u16>(bus.read_cfg16(dev.bdf, 0x04u) | u16{0x0406u}));

    const usize span = as<usize>((dev.bars[0].size > 0x20000u) ? 0x20000u : dev.bars[0].size);
    auto r = mmu_map_mmio(dev.bars[0].phys_addr, span);
    if (r.is_err()) return r.error();
    m_mapped = static_cast<u8*>(r.value());
    m_mapped_bytes = span;
    m_live_mmio = LiveMmioIo(m_mapped, m_mapped_bytes);
    const Error e = init_mmio(pages, m_live_mmio, dev.device_id);
    if (e.is_err()) {
        shutdown();
        return e;
    }

    const u32 cpus = online_cpu_count();
    const u32 rt_cpu = (cpus > 2u) ? (cpus - 2u) : ((cpus > 1u) ? (cpus - 1u) : 0u);
    PcieMsiHandle msi{};
    if (bus.enable_msi_or_msix(dev, &IntelE1000eDevice::msi_isr_thunk, this, rt_cpu, msi).is_ok()) {
        m_irq_pci = &bus;
        m_msi_handle = msi;
        if (msi.cap_id == kPciCapIdMsix && dev.device_id == 0x10D3u) {
            // 82574L MSI-X: map RxQ0 -> vector 0 (bit 3 = RxQ0 valid).
            m_live_mmio.write32(kRegIvar, 0x00000008u);
            m_live_mmio.write32(kRegCtrlExt, m_live_mmio.read32(kRegCtrlExt) | (1u << 31) | (1u << 24));
        }
        m_live_mmio.write32(kRegItr, 0u);
        m_live_mmio.write32(kRegEitr0, 0u);
        m_irq_enabled.store(true, MemoryOrder::Release);
        arm_rx_irq();
    }
    return Error::ok();
}
#endif

void IntelE1000eDevice::shutdown() noexcept {
    m_irq_enabled.store(false, MemoryOrder::Release);
    if (m_msi_handle.active && m_irq_pci) {
        m_irq_pci->disable_msi_or_msix(m_msi_handle);
    }
    m_irq_pci = nullptr;
    m_msi_handle = {};

    LockGuard<Mutex> tlk(m_tx_mu);
    LockGuard<Mutex> rlk(m_rx_mu);
    if (m_mmio && m_initialized) {
        m_mmio->write32(kRegRctl, 0u);
        m_mmio->write32(kRegTctl, 0u);
        m_mmio->write32(kRegImc, 0xFFFFFFFFu);
    }
    m_dma.reset();
#if defined(KEEL_FREESTANDING)
    if (m_mapped && m_mapped_bytes > 0u) {
        mmu_unmap_mmio(m_mapped, m_mapped_bytes);
    }
#endif
    m_mapped = nullptr;
    m_mapped_bytes = 0u;
    m_live_mmio = {};
    m_mmio = nullptr;
    m_rx_ring_count = 0u;
    m_tx_ring_count = 0u;
    m_tx_bufs_off = 0u;
    m_initialized = false;
}

Error IntelE1000eDevice::send_frame(ByteRef frame) noexcept {
    LockGuard<Mutex> lk(m_tx_mu);
    const usize max_wire = max_eth_frame_for_mtu(m_mtu);
    if (!m_initialized || !m_mmio || frame.empty() || frame.size() > max_wire || frame.size() > kSlotBytes) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    auto* tx = reinterpret_cast<E1000eTxDesc*>(m_dma.virt() + kTxDescOff);
    const usize idx = as<usize>(m_tx_tail) % m_tx_ring_count;
    bool ready = false;
    for (u32 spin = 0u; spin < 200000u; ++spin) {
        if ((static_cast<const volatile u8*>(&tx[idx].status)[0] & 0x01u) != 0u) {
            ready = true;
            break;
        }
        cpu_relax();
    }
    if (!ready) {
        return Error{ErrorCode::WouldBlock, 0};
    }
    u8* dst = m_dma.virt() + m_tx_bufs_off + idx * kSlotBytes;
    const usize wire_len = (frame.size() < 60u) ? 60u : frame.size();
    mem_copy(dst, frame.data(), frame.size());
    if (wire_len > frame.size()) {
        mem_zero(dst + frame.size(), wire_len - frame.size());
    }
    tx[idx].length = as<u16>(wire_len);
    tx[idx].cso = 0u;
    tx[idx].cmd = 0x0Bu; // EOP | IFCS | RS
    tx[idx].status = 0u;
    tx[idx].css = 0u;
    tx[idx].special = 0u;
    dma_wmb();
    m_tx_tail = as<u32>((idx + 1u) % m_tx_ring_count);
    m_mmio->write32(kRegTdt, m_tx_tail);
    m_tx_packets.fetch_add(1u, MemoryOrder::Relaxed);
    m_tx_bytes.fetch_add(as<u64>(frame.size()), MemoryOrder::Relaxed);
    return Error::ok();
}

usize IntelE1000eDevice::poll_rx_meta(FunctionRef<void(const NetRxFrame&)> on_frame,
                                      usize budget) noexcept {
    if (budget == 0u) return 0u;
    LockGuard<Mutex> lk(m_rx_mu);
    if (!m_initialized || !m_mmio) return 0u;

    const u32 mpc = m_mmio->read32(kRegMpc);
    if (mpc != 0u) m_rx_fifo_overruns.fetch_add(as<u64>(mpc), MemoryOrder::Relaxed);
    const u32 crc_e = m_mmio->read32(kRegCrcerrs);
    if (crc_e != 0u) m_rx_crc_errors.fetch_add(as<u64>(crc_e), MemoryOrder::Relaxed);

    auto* rx = reinterpret_cast<E1000eRxDesc*>(m_dma.virt() + kRxDescOff);
    const usize max_wire = max_eth_frame_for_mtu(m_mtu);
    usize delivered = 0u;
    usize scanned = 0u;
    bool any_recycled = false;
    u32 last_recycled_idx = 0u;
    while (delivered < budget && scanned < m_rx_ring_count) {
        ++scanned;
        const usize idx = as<usize>(m_rx_cur);
        const u8 st = *static_cast<const volatile u8*>(&rx[idx].status);
        if ((st & 0x01u) == 0u) break;
        dma_rmb();
        const usize len = as<usize>(rx[idx].length);
        const u8 errs = rx[idx].errors;
        if ((errs & 0x1Fu) != 0u) {
            m_rx_crc_errors.fetch_add(1u, MemoryOrder::Relaxed);
        } else if (len > 0u && len <= max_wire && len <= kSlotBytes && (st & 0x02u) != 0u) {
            const bool l3_ok = m_hw_rx_csum && ((st & 0x40u) != 0u) && ((errs & 0x40u) == 0u);
            const bool l4_ok = m_hw_rx_csum && ((st & 0x20u) != 0u) && ((errs & 0x20u) == 0u);
            const ByteRef view(m_dma.virt() + kRxBufsOff + idx * kSlotBytes, len);
            if (on_frame) {
                on_frame(NetRxFrame{view, l3_ok, l4_ok});
            }
            ++delivered;
            m_rx_packets.fetch_add(1u, MemoryOrder::Relaxed);
            m_rx_bytes.fetch_add(as<u64>(len), MemoryOrder::Relaxed);
        }
        *static_cast<volatile u8*>(&rx[idx].status) = 0u;
        rx[idx].errors = 0u;
        any_recycled = true;
        last_recycled_idx = as<u32>(idx);
        m_rx_cur = as<u32>((idx + 1u) % m_rx_ring_count);
    }
    if (any_recycled) {
        dma_wmb();
        m_mmio->write32(kRegRdt, last_recycled_idx);
    }
    return delivered;
}

usize IntelE1000eDevice::poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept {
    return poll_rx_meta(
        [&](const NetRxFrame& f) {
            if (on_frame) on_frame(f.bytes);
        },
        Limits<usize>::kMax
    );
}

} // namespace cmdeck
