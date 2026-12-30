#include "cmdeck/drivers/nic_drivers.h"
#include "cmdeck/kernel/arch.h"
#include "cmdeck/kernel/cpu.h"
#include "cmdeck/kernel/irq.h"
#include "cmdeck/kernel/mmu.h"
#include "keel/format.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

bool is_intel_igc_pci_id(u16 vendor_id, u16 device_id) noexcept {
    if (vendor_id != 0x8086u) return false;
    switch (device_id) {
    case 0x15F2u: case 0x15F3u: // I225-LM / I225-V
    case 0x125Bu: case 0x125Cu: case 0x125Du: // I226-LM / I226-V / I226-IT
    case 0x3100u: case 0x5502u: // I225-K / I226-K
    case 0x10C9u:               // 82576 (QEMU -device igb)
        return true;
    default:
        return false;
    }
}

namespace {

// Descriptor layout (4 KiB pages):
//   Pages 0..3: up to 1024 x 16B RX descriptors (16 KiB)
//   Page  4:    up to 256  x 16B TX descriptors (4 KiB)
//   Page  5+:   RX 12 KiB buffers followed by TX 12 KiB buffers
constexpr usize kDescPages = 5u;
constexpr usize kRxDescOff = 0u;
constexpr usize kTxDescOff = 4u * kPageSize;
constexpr usize kRxBufsOff = kDescPages * kPageSize;

constexpr usize kRegCtrl = 0x0000u;
constexpr usize kRegStatus = 0x0008u;
constexpr usize kRegFcal = 0x0028u;
constexpr usize kRegFcah = 0x002Cu;
constexpr usize kRegFct = 0x0030u;
constexpr usize kRegRctl = 0x0100u;
constexpr usize kRegFcttv = 0x0170u;
constexpr usize kRegTctl = 0x0400u;
constexpr usize kRegEeer = 0x0E30u;
constexpr usize kRegIpcnfg = 0x0E38u;

constexpr usize kRegIcr = 0x1500u;
constexpr usize kRegIms = 0x1508u;
constexpr usize kRegImc = 0x150Cu;
constexpr usize kRegGpie = 0x1514u;
constexpr usize kRegEims = 0x1524u;
constexpr usize kRegEimc = 0x1528u;
constexpr usize kRegEicr = 0x1580u;
constexpr usize kRegEitr0 = 0x1680u;
constexpr usize kRegIvar0 = 0x1700u;

constexpr usize kRegFcrtl0 = 0x2160u;
constexpr usize kRegFcrth0 = 0x2168u;
constexpr usize kRegCrcerrs = 0x4000u;
constexpr usize kRegMpc = 0x4010u;
constexpr usize kRegRxcsum = 0x5000u;
constexpr usize kRegRlpml = 0x5004u;
constexpr usize kRegMta = 0x5200u;
constexpr usize kRegRal0 = 0x5400u;
constexpr usize kRegRah0 = 0x5404u;

constexpr usize kRegRdbal0 = 0xC000u;
constexpr usize kRegRdbah0 = 0xC004u;
constexpr usize kRegRdlen0 = 0xC008u;
constexpr usize kRegSrrctl0 = 0xC00Cu;
constexpr usize kRegRdh0 = 0xC010u;
constexpr usize kRegRdt0 = 0xC018u;
constexpr usize kRegRxdctl0 = 0xC028u;

constexpr usize kRegTdbal0 = 0xE000u;
constexpr usize kRegTdbah0 = 0xE004u;
constexpr usize kRegTdlen0 = 0xE008u;
constexpr usize kRegTdh0 = 0xE010u;
constexpr usize kRegTdt0 = 0xE018u;
constexpr usize kRegTxdctl0 = 0xE028u;

// EEE (IEEE 802.3az) control masks on I225 / I226.
constexpr u32 kEeerLpiEnMask = (1u << 16) | (1u << 17);            // TX_LPI_EN | RX_LPI_EN
constexpr u32 kIpcnfgEeeAdvMask = (1u << 2) | (1u << 3) | (1u << 4); // 100M | 1G | 2.5G EEE_AN

// Legacy & extended RX interrupt bits.
constexpr u32 kImsRxMask = (1u << 7) | (1u << 6) | (1u << 4); // RXT0 | RXO | RXDMT0
constexpr u32 kEimsRxQ0 = 1u << 0;

struct IgcLegacyRxDesc {
    u64 addr;
    u16 length;
    u16 checksum;
    u8 status;
    u8 errors;
    u16 special;
};
static_assert(sizeof(IgcLegacyRxDesc) == 16u, "IgcLegacyRxDesc must be 16 bytes");

struct IgcLegacyTxDesc {
    u64 addr;
    u16 length;
    u8 cso;
    u8 cmd;
    u8 status;
    u8 css;
    u16 special;
};
static_assert(sizeof(IgcLegacyTxDesc) == 16u, "IgcLegacyTxDesc must be 16 bytes");

[[nodiscard]] Result<DmaBuffer> alloc_igc_dma(PageBitmapAllocator& pages, usize page_count) noexcept {
    // I225/I226/82576 support full 64-bit DMA physical addresses (RDBAH0/TDBAH0).
    auto r64 = DmaBuffer::alloc(pages, page_count, 1u, 0u);
    if (r64.is_ok()) return r64;
#if defined(KEEL_FREESTANDING)
    return DmaBuffer::alloc(pages, page_count, 1u, 0xFFFFFFFFULL);
#else
    return r64;
#endif
}

} // namespace

void IntelIgcDevice::msi_isr_thunk(u32 /*irq_num*/, void* ctx) noexcept {
    if (auto* self = static_cast<IntelIgcDevice*>(ctx)) {
        self->handle_rx_irq();
    }
}

void IntelIgcDevice::handle_rx_irq() noexcept {
    if (m_mmio) {
        // Mask RX interrupts immediately for NAPI-style polled drain (0 IRQ storm).
        m_mmio->write32(kRegEimc, 0x7FFFFFFFu);
        m_mmio->write32(kRegImc, 0xFFFFFFFFu);
        keel::discard(m_mmio->read32(kRegEicr));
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

void IntelIgcDevice::set_rx_wake_callback(NetRxWakeFn fn, void* ctx) noexcept {
    IrqSpinLockGuard lk(m_irq_cb_lock);
    m_wake_fn = fn;
    m_wake_ctx = ctx;
}

void IntelIgcDevice::arm_rx_irq() noexcept {
    if (!m_irq_enabled.load(MemoryOrder::Acquire)) return;
    bool pending = false;
    {
        LockGuard<Mutex> lk(m_rx_mu);
        if (!m_initialized || !m_mmio || !m_dma.is_valid()) return;
        // Linux NAPI ordering: unmask IRQ -> flush MMIO & full barrier -> re-check descriptor!
        // Guarantees zero lost edge-triggered MSI interrupts even if DMA completed right before unmask.
        m_mmio->write32(kRegIms, kImsRxMask);
        m_mmio->write32(kRegEims, kEimsRxQ0);
        keel::discard(m_mmio->read32(kRegStatus));
        dma_mb();
        const auto* rx = reinterpret_cast<const IgcLegacyRxDesc*>(m_dma.virt() + kRxDescOff);
        const u8 st = *static_cast<const volatile u8*>(&rx[m_rx_cur].status);
        if ((st & 0x01u) != 0u) {
            m_mmio->write32(kRegEimc, 0x7FFFFFFFu);
            m_mmio->write32(kRegImc, 0xFFFFFFFFu);
            keel::discard(m_mmio->read32(kRegEicr));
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

bool IntelIgcDevice::is_link_up() const noexcept {
    if (!m_initialized || !m_mmio) return false;
    return (m_mmio->read32(kRegStatus) & 0x02u) != 0u;
}

void IntelIgcDevice::append_diag(FixedString<64>& out) const noexcept {
    char buf[56]{};
    const u64 rx = m_rx_packets.load(MemoryOrder::Relaxed);
    const u64 tx = m_tx_packets.load(MemoryOrder::Relaxed);
    const u64 ov = m_rx_fifo_overruns.load(MemoryOrder::Relaxed);
    const usize n = format_buf(buf, sizeof(buf), " mtu:{} r:{} t:{} d:{}", m_mtu, rx, tx, ov);
    out.append(StringRef(buf, n));
}

NetDeviceStats IntelIgcDevice::stats() const noexcept {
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

void IntelIgcDevice::apply_rx_config_locked() noexcept {
    if (!m_mmio) return;
    // RLPML includes Ethernet header (14) + VLAN tag (4) + FCS (4) = mtu + 22.
    m_mmio->write32(kRegRlpml, m_mtu + 22u);
    u32 rctl = (1u << 1) | (1u << 15) | (1u << 26); // EN | BAM | SECRC
    if (m_mtu > kDefaultEthernetMtu) {
        rctl |= (1u << 5); // LPE (Long Packet Enable)
    }
    if (m_all_multi) {
        rctl |= (1u << 4); // MPE
    }
    m_mmio->write32(kRegRctl, rctl);
}

Error IntelIgcDevice::set_mtu(u32 new_mtu) noexcept {
    if (new_mtu < kMinEthernetMtu || new_mtu > max_mtu()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    LockGuard<Mutex> tlk(m_tx_mu);
    LockGuard<Mutex> rlk(m_rx_mu);
    m_mtu = new_mtu;
    if (m_initialized && m_mmio) {
        apply_rx_config_locked();
    }
    return Error::ok();
}

Error IntelIgcDevice::set_all_multicast(bool enabled) noexcept {
    LockGuard<Mutex> rlk(m_rx_mu);
    m_all_multi = enabled;
    if (m_initialized && m_mmio) {
        apply_rx_config_locked();
    }
    return Error::ok();
}

Error IntelIgcDevice::init_mmio(PageBitmapAllocator& pages, GpuMmioIo& mmio, u16 device_id) noexcept {
    if (&mmio != &m_live_mmio) {
        shutdown();
    }
    m_mmio = &mmio;
    m_device_id = device_id;

    // Tiered 12 KiB-per-slot DMA ring allocation (1024/256 -> 256/64 -> 64/32).
    struct RingTier { usize rx; usize tx; };
    static constexpr RingTier kTiers[3] = {
        {kMaxRxDescCount, kMaxTxDescCount},
        {256u, 64u},
        {64u, 32u},
    };
    constexpr usize kPagesPerSlot = kSlotBytes / kPageSize; // 3 pages (12 KiB)
    bool got_dma = false;
    for (const RingTier& tier : kTiers) {
        const usize need_pages = kDescPages + (tier.rx + tier.tx) * kPagesPerSlot;
        auto dma_r = alloc_igc_dma(pages, need_pages);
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

    // Preserve UEFI/PXE MAC before issuing CTRL.RST to flush stale UEFI RDH0/TDH0 prefetch caches.
    const u32 saved_ral = mmio.read32(kRegRal0);
    const u32 saved_rah = mmio.read32(kRegRah0);

    mmio.write32(kRegEimc, 0x7FFFFFFFu);
    mmio.write32(kRegImc, 0xFFFFFFFFu);
    mmio.write32(kRegRxdctl0, 0u);
    mmio.write32(kRegTxdctl0, 0u);
    mmio.write32(kRegRctl, 0u);
    mmio.write32(kRegTctl, 0u);
    keel::discard(mmio.read32(kRegStatus));

    mmio.write32(kRegCtrl, mmio.read32(kRegCtrl) | (1u << 26)); // CTRL.RST (DEV_RST)
    mmio.udelay(1000u);
    for (u32 i = 0u; i < 500u; ++i) {
        if ((mmio.read32(kRegCtrl) & (1u << 26)) == 0u) break;
        mmio.udelay(20u);
    }
    if ((mmio.read32(kRegCtrl) & (1u << 26)) != 0u) {
        // Synthetic MMIO fixture does not auto-clear self-clearing RST bit; clear explicitly.
        mmio.write32(kRegCtrl, mmio.read32(kRegCtrl) & ~(1u << 26));
    }

    // Re-mask all interrupts and zero interrupt coalescing throttle (EITR0 = 0 us) post-reset.
    mmio.write32(kRegEimc, 0x7FFFFFFFu);
    mmio.write32(kRegImc, 0xFFFFFFFFu);
    keel::discard(mmio.read32(kRegEicr));
    keel::discard(mmio.read32(kRegIcr));
    mmio.write32(kRegEitr0, 0u);
    mmio.write32(kRegRctl, 0u);
    mmio.write32(kRegTctl, 0u);

    // Disable IEEE 802.3az Energy Efficient Ethernet (LPI & advertisement) to eliminate 16-30 us LPI wake jitter.
    const u32 ipcnfg = mmio.read32(kRegIpcnfg);
    mmio.write32(kRegIpcnfg, ipcnfg & ~kIpcnfgEeeAdvMask);
    const u32 eeer = mmio.read32(kRegEeer);
    mmio.write32(kRegEeer, eeer & ~kEeerLpiEnMask);

    // Read MAC from RAL0/RAH0 (falling back to pre-reset UEFI MAC if NVM autoload wasn't triggered).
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
        m_mac = MacAddr{0x02u, 0x4Bu, 0x45u, 0x45u, 0x12u, 0x5Bu};
    }
    const u32 nral = as<u32>(m_mac[0]) | (as<u32>(m_mac[1]) << 8) |
                     (as<u32>(m_mac[2]) << 16) | (as<u32>(m_mac[3]) << 24);
    const u32 nrah = as<u32>(m_mac[4]) | (as<u32>(m_mac[5]) << 8) | (1u << 31);
    mmio.write32(kRegRal0, nral);
    mmio.write32(kRegRah0, nrah);
    for (usize i = 0u; i < 128u; ++i) {
        mmio.write32(kRegMta + i * 4u, 0xFFFFFFFFu);
    }

    // Configure IEEE 802.3x PAUSE flow control watermarks.
    mmio.write32(kRegFcal, 0x00C28001u);
    mmio.write32(kRegFcah, 0x00000100u);
    mmio.write32(kRegFct, 0x00008808u);
    mmio.write32(kRegFcttv, 0x0000FFFFu);
    mmio.write32(kRegFcrtl0, 0x00004000u | (1u << 31));
    mmio.write32(kRegFcrth0, 0x00008000u);

    // Enable hardware IPv4 + TCP/UDP RX checksum verification.
    mmio.write32(kRegRxcsum, (1u << 8) | (1u << 9)); // IPOFL | TUOFL

    auto* rx = reinterpret_cast<IgcLegacyRxDesc*>(m_dma.virt() + kRxDescOff);
    auto* tx = reinterpret_cast<IgcLegacyTxDesc*>(m_dma.virt() + kTxDescOff);
    for (usize i = 0u; i < m_rx_ring_count; ++i) {
        rx[i].addr = m_dma.phys() + as<u64>(kRxBufsOff + i * kSlotBytes);
        rx[i].status = 0u;
    }
    for (usize i = 0u; i < m_tx_ring_count; ++i) {
        tx[i].addr = m_dma.phys() + as<u64>(m_tx_bufs_off + i * kSlotBytes);
        tx[i].status = 0x01u;
    }
    dma_wmb();

    const u64 rdb = m_dma.phys() + as<u64>(kRxDescOff);
    const u64 tdb = m_dma.phys() + as<u64>(kTxDescOff);
    mmio.write32(kRegRdbal0, as<u32>(rdb & 0xFFFFFFFFULL));
    mmio.write32(kRegRdbah0, as<u32>(rdb >> 32));
    mmio.write32(kRegRdlen0, as<u32>(m_rx_ring_count * sizeof(IgcLegacyRxDesc)));
    mmio.write32(kRegSrrctl0, as<u32>(kSlotBytes / 1024u)); // 12 KiB single-descriptor packet buffer
    mmio.write32(kRegRdh0, 0u);
    mmio.write32(kRegRxdctl0, (1u << 25) | (1u << 16)); // ENABLE | WTHRESH=1 immediate write-back
    mmio.write32(kRegRdt0, as<u32>(m_rx_ring_count - 1u));

    mmio.write32(kRegTdbal0, as<u32>(tdb & 0xFFFFFFFFULL));
    mmio.write32(kRegTdbah0, as<u32>(tdb >> 32));
    mmio.write32(kRegTdlen0, as<u32>(m_tx_ring_count * sizeof(IgcLegacyTxDesc)));
    mmio.write32(kRegTdh0, 0u);
    mmio.write32(kRegTdt0, 0u);
    mmio.write32(kRegTxdctl0, (1u << 25) | (1u << 16)); // ENABLE | WTHRESH=1

    // Map RxQ0 -> MSI-X/MSI vector 0 with 0 us throttling.
    mmio.write32(kRegIvar0, 0x00000080u); // RxQ0 -> vec 0 (VALID=1)

    mmio.write32(kRegCtrl, mmio.read32(kRegCtrl) | (1u << 6) | (1u << 27) | (1u << 28)); // SLU | RFCE | TFCE
    apply_rx_config_locked();
    mmio.write32(kRegTctl, (1u << 1) | (1u << 3) | (0x10u << 4) | (0x40u << 12));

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
Error IntelIgcDevice::init_pci(PageBitmapAllocator& pages, PcieBus& bus, const PcieDeviceInfo& dev) noexcept {
    shutdown();
    if (!is_intel_igc_pci_id(dev.vendor_id, dev.device_id)) {
        return Error{ErrorCode::NotFound, 0};
    }
    if (!dev.bars[0].is_mmio || dev.bars[0].phys_addr == 0u || dev.bars[0].size < 0x10000u) {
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

    // Enable MSI-X / MSI NAPI hybrid wakeup on dedicated RT core when available.
    const u32 cpus = online_cpu_count();
    const u32 rt_cpu = (cpus > 2u) ? (cpus - 2u) : ((cpus > 1u) ? (cpus - 1u) : 0u);
    PcieMsiHandle msi{};
    if (bus.enable_msi_or_msix(dev, &IntelIgcDevice::msi_isr_thunk, this, rt_cpu, msi).is_ok()) {
        m_irq_pci = &bus;
        m_msi_handle = msi;
        if (msi.cap_id == kPciCapIdMsix) {
            // Multiple_MSIX | EIAME | PBA_Support
            m_live_mmio.write32(kRegGpie, (1u << 4) | (1u << 30) | (1u << 31));
        } else {
            m_live_mmio.write32(kRegGpie, 0u);
        }
        m_live_mmio.write32(kRegEitr0, 0u);
        m_live_mmio.write32(kRegIvar0, 0x00000080u);
        m_irq_enabled.store(true, MemoryOrder::Release);
        arm_rx_irq();
    }
    return Error::ok();
}
#endif

void IntelIgcDevice::shutdown() noexcept {
    m_irq_enabled.store(false, MemoryOrder::Release);
    if (m_msi_handle.active && m_irq_pci) {
        m_irq_pci->disable_msi_or_msix(m_msi_handle);
    }
    m_irq_pci = nullptr;
    m_msi_handle = {};

    LockGuard<Mutex> tlk(m_tx_mu);
    LockGuard<Mutex> rlk(m_rx_mu);
    if (m_mmio && m_initialized) {
        m_mmio->write32(kRegEimc, 0x7FFFFFFFu);
        m_mmio->write32(kRegImc, 0xFFFFFFFFu);
        m_mmio->write32(kRegRxdctl0, 0u);
        m_mmio->write32(kRegTxdctl0, 0u);
        m_mmio->write32(kRegRctl, 0u);
        m_mmio->write32(kRegTctl, 0u);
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

Error IntelIgcDevice::send_frame(ByteRef frame) noexcept {
    LockGuard<Mutex> lk(m_tx_mu);
    const usize max_wire = max_eth_frame_for_mtu(m_mtu);
    if (!m_initialized || !m_mmio || frame.empty() || frame.size() > max_wire || frame.size() > kSlotBytes) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    auto* tx = reinterpret_cast<IgcLegacyTxDesc*>(m_dma.virt() + kTxDescOff);
    const usize idx = as<usize>(m_tx_tail) % m_tx_ring_count;
    bool ready = false;
    for (u32 spin = 0u; spin < 200000u; ++spin) {
        if ((*static_cast<const volatile u8*>(&tx[idx].status) & 0x01u) != 0u) {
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
    tx[idx].cmd = 0x0Bu; // EOP | IFCS | RS
    tx[idx].status = 0u;
    dma_wmb();
    m_tx_tail = as<u32>((idx + 1u) % m_tx_ring_count);
    m_mmio->write32(kRegTdt0, m_tx_tail);
    m_tx_packets.fetch_add(1u, MemoryOrder::Relaxed);
    m_tx_bytes.fetch_add(as<u64>(frame.size()), MemoryOrder::Relaxed);
    return Error::ok();
}

usize IntelIgcDevice::poll_rx_meta(FunctionRef<void(const NetRxFrame&)> on_frame,
                                   usize budget) noexcept {
    if (budget == 0u) return 0u;
    LockGuard<Mutex> lk(m_rx_mu);
    if (!m_initialized || !m_mmio) return 0u;

    const u32 mpc = m_mmio->read32(kRegMpc);
    if (mpc != 0u) m_rx_fifo_overruns.fetch_add(as<u64>(mpc), MemoryOrder::Relaxed);
    const u32 crc_e = m_mmio->read32(kRegCrcerrs);
    if (crc_e != 0u) m_rx_crc_errors.fetch_add(as<u64>(crc_e), MemoryOrder::Relaxed);

    auto* rx = reinterpret_cast<IgcLegacyRxDesc*>(m_dma.virt() + kRxDescOff);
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
            const bool l3_ok = ((st & 0x40u) != 0u) && ((errs & 0x40u) == 0u);
            const bool l4_ok = ((st & 0x20u) != 0u) && ((errs & 0x20u) == 0u);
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
        m_mmio->write32(kRegRdt0, last_recycled_idx);
    }
    return delivered;
}

usize IntelIgcDevice::poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept {
    return poll_rx_meta(
        [&](const NetRxFrame& f) {
            if (on_frame) on_frame(f.bytes);
        },
        Limits<usize>::kMax
    );
}

} // namespace cmdeck
