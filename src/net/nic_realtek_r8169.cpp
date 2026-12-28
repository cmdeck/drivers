#include "cmdeck/drivers/nic_drivers.h"
#include "cmdeck/kernel/arch.h"
#include "cmdeck/kernel/irq.h"
#include "cmdeck/kernel/mmu.h"
#include "keel/format.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

bool is_realtek_r8169_pci_id(u16 vendor_id, u16 device_id) noexcept {
    if (vendor_id != 0x10ECu && vendor_id != 0x1186u) return false;
    switch (device_id) {
    case 0x8161u: // RTL8111/8168 (variants)
    case 0x8162u: // RTL8162
    case 0x8167u: // RTL8167
    case 0x8168u: // RTL8111/8168 1GbE
    case 0x8169u: // RTL8169
    case 0x8136u: // RTL810x Fast Ethernet
    case 0x2502u: // Killer E2500v2
    case 0x2600u: // Killer E2600
    case 0x3000u: // Killer E3000/E3100 2.5GbE
    case 0x8125u: // RTL8125 2.5GbE
    case 0x8126u: // RTL8126 5GbE
        return true;
    default:
        return false;
    }
}

namespace {

constexpr usize kDmaPages = 97u; // 1 descriptor page + 64 RX buffer pages + 32 TX buffer pages
constexpr usize kRxDescOff = 0u; // 128 * 16 = 2048 bytes
constexpr usize kTxDescOff = 2048u; // 64 * 16 = 1024 bytes (256-byte aligned)
constexpr usize kRxBufsOff = 1u * kPageSize;
constexpr usize kTxBufsOff = 65u * kPageSize;

constexpr usize kRegMac0 = 0x00u;
constexpr usize kRegMac4 = 0x04u;
constexpr usize kRegMar0 = 0x08u;
constexpr usize kRegMar4 = 0x0Cu;
constexpr usize kRegTnpdsLo = 0x20u;
constexpr usize kRegTnpdsHi = 0x24u;
constexpr usize kRegCmd = 0x37u;
constexpr usize kRegTpPoll8168 = 0x38u;
constexpr usize kRegImr8125 = 0x38u;
constexpr usize kRegIsr8125 = 0x3Cu;
constexpr usize kRegTpPoll8125 = 0x90u;
constexpr usize kRegImr = 0x3Cu;
constexpr usize kRegIsr = 0x3Eu;
constexpr usize kRegTxConfig = 0x40u;
constexpr usize kRegRxConfig = 0x44u;
constexpr usize kRegCfg9346 = 0x50u;
constexpr usize kRegPhyStatus = 0x6Cu;
constexpr usize kRegRms = 0xDAu;
constexpr usize kRegCpCmd = 0xE0u;
constexpr usize kRegIntrMitigate = 0xE2u;
constexpr usize kRegRdsarLo = 0xE4u;
constexpr usize kRegRdsarHi = 0xE8u;
constexpr usize kRegMtps = 0xECu;
constexpr usize kRegMisc = 0xF0u;

constexpr u32 kMiscRxdvGatedEn = 1u << 19;
constexpr u32 kRxCfg8168 = (1u << 15) | (1u << 11) | (7u << 8) | 0x0Eu; // RX128_INT_EN | RX_EARLY_OFF | RX_DMA_BURST | AB | AM | APM (no RX_MULTI_EN for 2048B slots)
constexpr u32 kRxCfg8125 = (1u << 11) | (7u << 8) | 0x0Eu;              // RX_EARLY_OFF | RX_DMA_BURST | AB | AM | APM
constexpr u32 kTxCfgCommon = (3u << 24) | (7u << 8) | (1u << 7);        // IFG | TX_DMA_BURST | TXCFG_AUTO_FIFO

constexpr u16 kIsrRxOk = 0x0001u;
constexpr u16 kIsrRxErr = 0x0002u;
constexpr u16 kIsrRxDescUnavail = 0x0010u;
constexpr u16 kIsrRxFifoOvf = 0x0040u;
constexpr u16 kIsrRxClearMask = as<u16>(kIsrRxOk | kIsrRxErr | kIsrRxDescUnavail | kIsrRxFifoOvf);
constexpr u16 kIsrRxErrOvfMask = as<u16>(kIsrRxErr | kIsrRxDescUnavail | kIsrRxFifoOvf);

constexpr u32 kDescOwn = 1u << 31;
constexpr u32 kDescEor = 1u << 30;
constexpr u32 kDescFs = 1u << 29;
constexpr u32 kDescLs = 1u << 28;
constexpr u32 kRxDescRes = 1u << 21;

[[nodiscard]] Result<DmaBuffer> alloc_nic_dma(PageBitmapAllocator& pages, usize page_count) noexcept {
#if defined(KEEL_FREESTANDING)
    auto r = DmaBuffer::alloc(pages, page_count, 1u, 0xFFFFFFFFULL);
    if (r.is_ok()) return r;
#endif
    return DmaBuffer::alloc(pages, page_count, 1u, 0u);
}

struct R8169Desc {
    u32 opts1;
    u32 opts2;
    u64 addr;
};
static_assert(sizeof(R8169Desc) == 16u, "R8169Desc must be 16 bytes");

} // namespace

void RealtekR8169Device::append_diag(FixedString<64>& out) const noexcept {
    char buf[48]{};
    const u32 rx = m_rx_packets.load(MemoryOrder::Relaxed);
    const u32 tx = m_tx_packets.load(MemoryOrder::Relaxed);
    const u32 er = m_err_isr.load(MemoryOrder::Relaxed);
    if (er != 0u) {
        const usize n = format_buf(buf, sizeof(buf), " r:{} t:{} e:{:x}", rx, tx, er);
        out.append(StringRef(buf, n));
    } else {
        const usize n = format_buf(buf, sizeof(buf), " r:{} t:{}", rx, tx);
        out.append(StringRef(buf, n));
    }
}

bool RealtekR8169Device::is_link_up() const noexcept {
    if (!m_initialized || !m_mmio) return false;
    return (m_mmio->read8(kRegPhyStatus) & 0x02u) != 0u;
}

Error RealtekR8169Device::init_mmio(PageBitmapAllocator& pages, GpuMmioIo& mmio, u16 device_id) noexcept {
    if (&mmio != &m_live_mmio) {
        shutdown();
    }
    m_mmio = &mmio;
    m_is_8125 = (device_id == 0x8125u || device_id == 0x8126u || device_id == 0x2600u || device_id == 0x3000u);

    auto dma_r = alloc_nic_dma(pages, kDmaPages);
    if (dma_r.is_err()) {
        shutdown();
        return dma_r.error();
    }
    m_dma = keel::move(dma_r.value());
    mem_zero(m_dma.virt(), kPageSize);

    // Software reset (CR.RST = bit 4)
    mmio.write8(kRegCmd, 0x10u);
    for (u32 i = 0u; i < 200u && (mmio.read8(kRegCmd) & 0x10u) != 0u; ++i) {
        mmio.udelay(50u);
    }

    // Read factory MAC address
    for (usize i = 0u; i < 6u; ++i) {
        m_mac[i] = mmio.read8(kRegMac0 + i);
    }
    if (m_mac[0] == 0u && m_mac[1] == 0u && m_mac[2] == 0u && m_mac[3] == 0u) {
        m_mac = MacAddr{0x02u, 0x4Bu, 0x45u, 0x45u, 0x81u, 0x68u};
    }

    // Unlock config registers (Cfg9346_Unlock)
    mmio.write8(kRegCfg9346, 0xC0u);

    // Re-latch Receive Address Register via 32-bit writes (Linux rtl_rar_set).
    const u32 mac_lo = as<u32>(m_mac[0]) | (as<u32>(m_mac[1]) << 8) |
                       (as<u32>(m_mac[2]) << 16) | (as<u32>(m_mac[3]) << 24);
    const u32 mac_hi = as<u32>(m_mac[4]) | (as<u32>(m_mac[5]) << 8);
    mmio.write32(kRegMac4, mac_hi);
    keel::discard(mmio.read8(kRegCmd));
    mmio.write32(kRegMac0, mac_lo);
    keel::discard(mmio.read8(kRegCmd));

    if (m_is_8125) {
        // RTL8125/8126/Killer E2600 expose 32-bit IMR0 (0x38) and ISR0 (0x3C).
        mmio.write32(kRegImr8125, 0u);
        mmio.write32(kRegIsr8125, 0xFFFFFFFFu);
    } else {
        // RTL8168/8169/8136: disable interrupt mitigation and expose 16-bit IMR (0x3C) / ISR (0x3E).
        mmio.write16(kRegIntrMitigate, 0u);
        mmio.write16(kRegImr, 0u);
        mmio.write16(kRegIsr, 0xFFFFu);
    }

    auto* rx = reinterpret_cast<R8169Desc*>(m_dma.virt() + kRxDescOff);
    auto* tx = reinterpret_cast<R8169Desc*>(m_dma.virt() + kTxDescOff);
    for (usize i = 0u; i < kRxDescCount; ++i) {
        rx[i].addr = m_dma.phys() + as<u64>(kRxBufsOff + i * kSlotBytes);
        rx[i].opts2 = 0u;
        rx[i].opts1 = kDescOwn | as<u32>(kSlotBytes) | ((i + 1u == kRxDescCount) ? kDescEor : 0u);
    }
    for (usize i = 0u; i < kTxDescCount; ++i) {
        tx[i].addr = m_dma.phys() + as<u64>(kTxBufsOff + i * kSlotBytes);
        tx[i].opts2 = 0u;
        tx[i].opts1 = (i + 1u == kTxDescCount) ? kDescEor : 0u;
    }
    dma_wmb();

    // Program multicast hash filter (matching Linux rtl_set_rx_mode).
    mmio.write32(kRegMar0, 0xFFFFFFFFu);
    mmio.write32(kRegMar4, 0xFFFFFFFFu);

    // Program C+ Command Register (0xE0) matching Linux r8169_main.c.
    u16 cpcmd = mmio.read16(kRegCpCmd);
    cpcmd = as<u16>(cpcmd & ~u16{0xCC63u}); // Clear RxVlan(0x40)|RxChkSum(0x20)|INTT_MASK(0x03)|reserved
    if (!m_is_8125) {
        cpcmd = as<u16>(cpcmd | u16{0x2088u}); // Normal_mode(1<<13) | PktCntrDisable(1<<7) | PCIMulRW(1<<3)
        if ((m_dma.phys() + as<u64>(m_dma.size_bytes())) > 0x100000000ULL) {
            cpcmd = as<u16>(cpcmd | u16{0x0010u}); // PCIDAC for >4 GiB DMA addresses
        }
    }
    mmio.write16(kRegCpCmd, cpcmd);
    keel::discard(mmio.read16(kRegCpCmd));

    const u64 rdb = m_dma.phys() + as<u64>(kRxDescOff);
    const u64 tdb = m_dma.phys() + as<u64>(kTxDescOff);
    // Exact Linux rtl_set_rx_tx_desc_registers order: TX Hi/Lo then RX Hi/Lo.
    mmio.write32(kRegTnpdsHi, as<u32>(tdb >> 32));
    mmio.write32(kRegTnpdsLo, as<u32>(tdb & 0xFFFFFFFFULL));
    mmio.write32(kRegRdsarHi, as<u32>(rdb >> 32));
    mmio.write32(kRegRdsarLo, as<u32>(rdb & 0xFFFFFFFFULL));
    mmio.write16(kRegRms, as<u16>(kSlotBytes)); // 2048B max RX frame matching kSlotBytes (16-bit RMS)
    mmio.write8(kRegMtps, m_is_8125 ? 0x27u : 0x3Bu);

    // Clear RXDV_GATED_EN (bit 19) left latched by hardware reset on RTL8111G/H, RTL8168H, and RTL8125.
    mmio.write32(kRegMisc, mmio.read32(kRegMisc) & ~kMiscRxdvGatedEn);

    // Enable RE | TE before programming RCR/TCR (RTL8168/8125 silicon ignores RCR/TCR writes while disabled).
    mmio.write8(kRegCmd, 0x0Cu); // CmdRxEnb | CmdTxEnb
    keel::discard(mmio.read8(kRegCmd));
    mmio.write32(kRegRxConfig, m_is_8125 ? kRxCfg8125 : kRxCfg8168);
    mmio.write32(kRegTxConfig, kTxCfgCommon);
    mmio.write8(kRegCfg9346, 0x00u); // Lock config registers (Cfg9346_Lock)
    keel::discard(mmio.read8(kRegCmd));

    m_rx_cur = 0u;
    m_tx_tail = 0u;
    m_rx_packets.store(0u, MemoryOrder::Relaxed);
    m_tx_packets.store(0u, MemoryOrder::Relaxed);
    m_err_isr.store(0u, MemoryOrder::Relaxed);
    m_resync_ticks = 0u;
    m_initialized = true;
    return Error::ok();
}

#if defined(KEEL_FREESTANDING)
Error RealtekR8169Device::init_pci(PageBitmapAllocator& pages, PcieBus& bus, const PcieDeviceInfo& dev) noexcept {
    shutdown();
    if (!is_realtek_r8169_pci_id(dev.vendor_id, dev.device_id)) {
        return Error{ErrorCode::NotFound, 0};
    }
    // Prefer MMIO BAR2 (standard on RTL8168/8125), fall back to BAR1/BAR0/BAR4.
    const PcieBar* bar = nullptr;
    static constexpr usize kBarOrder[4] = {2u, 1u, 0u, 4u};
    for (usize bi : kBarOrder) {
        if (dev.bars[bi].is_mmio && dev.bars[bi].phys_addr != 0u &&
            (dev.bars[bi].size >= 0x100u || dev.bars[bi].size == 0u)) {
            bar = &dev.bars[bi];
            break;
        }
    }
    if (!bar) {
        return Error{ErrorCode::NotFound, 0};
    }
    // Wake PCI Power Management state D3hot -> D0 before touching MMIO registers.
    const u8 pm_cap = bus.find_capability(dev.bdf, 0x01u);
    if (pm_cap != 0u) {
        const u16 pmcsr = bus.read_cfg16(dev.bdf, as<u16>(pm_cap + 4u));
        if ((pmcsr & 0x03u) != 0u) {
            bus.write_cfg16(dev.bdf, as<u16>(pm_cap + 4u), as<u16>(pmcsr & ~0x03u));
            sleep_us(10000u);
        }
    }
    // Disable PCIe Enable No Snoop & ASPM L0s/L1 + Clock PM so DMA is cache-coherent and never sleeps.
    const u8 exp_cap = bus.find_capability(dev.bdf, 0x10u);
    if (exp_cap != 0u) {
        // Clear Enable No Snoop (bit 11) in Device Control (+0x08) so all PCIe DMA snoops CPU caches.
        const u16 dev_ctl = bus.read_cfg16(dev.bdf, as<u16>(exp_cap + 0x08u));
        bus.write_cfg16(dev.bdf, as<u16>(exp_cap + 0x08u), as<u16>(dev_ctl & ~u16{0x0800u}));
        // Disable ASPM L0s/L1 (bits 1:0) & Clock PM (bit 8) in Link Control (+0x10).
        const u16 lnk_ctl = bus.read_cfg16(dev.bdf, as<u16>(exp_cap + 0x10u));
        bus.write_cfg16(dev.bdf, as<u16>(exp_cap + 0x10u), as<u16>(lnk_ctl & ~u16{0x0103u}));
    }
    bus.enable_bus_master_mmio(dev.bdf);
    // Disable legacy INTx (Command bit 10) while running polled RX/TX.
    bus.write_cfg16(dev.bdf, 0x04u, as<u16>(bus.read_cfg16(dev.bdf, 0x04u) | u16{0x0406u}));
    const u64 raw_size = (bar->size == 0u) ? 0x1000ULL : bar->size;
    const usize span = as<usize>((raw_size > 0x4000u) ? 0x4000u : raw_size);
    auto r = mmu_map_mmio(bar->phys_addr, span);
    if (r.is_err()) return r.error();
    m_mapped = static_cast<u8*>(r.value());
    m_mapped_bytes = span;
    m_live_mmio = LiveMmioIo(m_mapped, m_mapped_bytes);
    const Error e = init_mmio(pages, m_live_mmio, dev.device_id);
    if (e.is_err()) shutdown();
    return e;
}
#endif

void RealtekR8169Device::shutdown() noexcept {
    LockGuard<Mutex> tlk(m_tx_mu);
    LockGuard<Mutex> rlk(m_rx_mu);
    if (m_mmio && m_initialized) {
        m_mmio->write8(kRegCmd, 0x00u);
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
    m_rx_packets.store(0u, MemoryOrder::Relaxed);
    m_tx_packets.store(0u, MemoryOrder::Relaxed);
    m_err_isr.store(0u, MemoryOrder::Relaxed);
    m_resync_ticks = 0u;
    m_is_8125 = false;
    m_initialized = false;
}

Error RealtekR8169Device::send_frame(ByteRef frame) noexcept {
    LockGuard<Mutex> lk(m_tx_mu);
    if (!m_initialized || !m_mmio || frame.empty() || frame.size() > 1536u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    auto* tx = reinterpret_cast<R8169Desc*>(m_dma.virt() + kTxDescOff);
    const usize idx = as<usize>(m_tx_tail) % kTxDescCount;
    bool ready = false;
    for (u32 spin = 0u; spin < 200000u; ++spin) {
        if ((*static_cast<const volatile u32*>(&tx[idx].opts1) & kDescOwn) == 0u) {
            ready = true;
            break;
        }
        cpu_relax();
    }
    if (!ready) {
        return Error{ErrorCode::WouldBlock, 0};
    }
    u8* dst = m_dma.virt() + kTxBufsOff + idx * kSlotBytes;
    const usize wire_len = (frame.size() < 60u) ? 60u : frame.size();
    mem_copy(dst, frame.data(), frame.size());
    if (wire_len > frame.size()) {
        mem_zero(dst + frame.size(), wire_len - frame.size());
    }
    const u32 eor = (idx + 1u == kTxDescCount) ? kDescEor : 0u;
    *static_cast<volatile u32*>(&tx[idx].opts2) = 0u;
    dma_wmb();
    *static_cast<volatile u32*>(&tx[idx].opts1) = kDescOwn | kDescFs | kDescLs | eor | as<u32>(wire_len);
    dma_wmb();
    m_tx_tail = as<u32>((idx + 1u) % kTxDescCount);
    m_mmio->write8(m_is_8125 ? kRegTpPoll8125 : kRegTpPoll8168, m_is_8125 ? 0x01u : 0x40u);
    keel::discard(m_mmio->read8(kRegCmd)); // Flush posted PCIe doorbell write
    m_tx_packets.fetch_add(1u, MemoryOrder::Relaxed);
    return Error::ok();
}

usize RealtekR8169Device::poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept {
    LockGuard<Mutex> lk(m_rx_mu);
    if (!m_initialized || !m_mmio) return 0u;

    auto* rx = reinterpret_cast<R8169Desc*>(m_dma.virt() + kRxDescOff);
    // Self-resync if m_rx_cur points at an OWN=1 slot while hardware wrote to a later slot
    // (guards against cache-line sharing / transient descriptor desync on real silicon).
    if ((*static_cast<const volatile u32*>(&rx[m_rx_cur].opts1) & kDescOwn) != 0u) {
        bool found_other = false;
        for (usize step = 1u; step < kRxDescCount; ++step) {
            const usize cand = (as<usize>(m_rx_cur) + step) % kRxDescCount;
            if ((*static_cast<const volatile u32*>(&rx[cand].opts1) & kDescOwn) == 0u) {
                found_other = true;
                ++m_resync_ticks;
                if (m_resync_ticks >= 2u) {
                    m_rx_cur = as<u32>(cand);
                    m_resync_ticks = 0u;
                }
                break;
            }
        }
        if (!found_other) {
            m_resync_ticks = 0u;
        }
    } else {
        m_resync_ticks = 0u;
    }

    usize delivered = 0u;
    for (usize i = 0u; i < kRxDescCount; ++i) {
        const usize idx = as<usize>(m_rx_cur);
        const u32 flags = *static_cast<const volatile u32*>(&rx[idx].opts1);
        if ((flags & kDescOwn) != 0u) break;
        dma_rmb();
        const usize len = as<usize>(flags & 0x3FFFu);
        if ((flags & kRxDescRes) == 0u &&
            (flags & (kDescFs | kDescLs)) == (kDescFs | kDescLs) &&
            len > 4u && len <= kSlotBytes) {
            on_frame(ByteRef(m_dma.virt() + kRxBufsOff + idx * kSlotBytes, len - 4u)); // strip FCS
            ++delivered;
        }
        const u32 eor = (idx + 1u == kRxDescCount) ? kDescEor : 0u;
        *static_cast<volatile u32*>(&rx[idx].opts2) = 0u;
        dma_wmb();
        *static_cast<volatile u32*>(&rx[idx].opts1) = kDescOwn | eor | as<u32>(kSlotBytes);
        dma_wmb();
        m_rx_cur = as<u32>((idx + 1u) % kRxDescCount);
    }

    if (delivered > 0u) {
        m_rx_packets.fetch_add(as<u32>(delivered), MemoryOrder::Relaxed);
    }

    const u32 isr = m_is_8125 ? m_mmio->read32(kRegIsr8125) : as<u32>(m_mmio->read16(kRegIsr));
    const u32 rx_isr = isr & as<u32>(kIsrRxClearMask);
    if (rx_isr != 0u) {
        if (m_is_8125) {
            m_mmio->write32(kRegIsr8125, rx_isr);
        } else {
            m_mmio->write16(kRegIsr, as<u16>(rx_isr));
        }
    }
    const u32 err_isr = isr & as<u32>(kIsrRxErrOvfMask);
    if (err_isr != 0u) {
        m_err_isr.fetch_or(err_isr, MemoryOrder::Relaxed);
        if ((m_mmio->read8(kRegCmd) & 0x0Cu) != 0x0Cu) {
            m_mmio->write8(kRegCmd, 0x0Cu);
        }
    }
    return delivered;
}

} // namespace cmdeck
