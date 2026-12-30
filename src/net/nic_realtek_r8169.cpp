#include "cmdeck/drivers/nic_drivers.h"
#include "cmdeck/kernel/arch.h"
#include "cmdeck/kernel/cpu.h"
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

u32 realtek_r8169_max_mtu_for_device(u16 device_id) noexcept {
    // RTL810x 10/100 Fast Ethernet (0x8136) supports standard 1500 MTU only;
    // RTL8111/8168/8169/8125/8126 support 9 KiB Jumbo Frames.
    if (device_id == 0x8136u) {
        return kDefaultEthernetMtu;
    }
    return kJumboEthernetMtu;
}

namespace {

// Descriptor layout (4 KiB pages):
//   Pages 0..3: up to 1024 x 16B RX descriptors (16 KiB, 256-byte aligned)
//   Page  4:    up to 256  x 16B TX descriptors (4 KiB,  256-byte aligned)
//   Page  5+:   RX 12 KiB buffers followed by TX 12 KiB buffers
// Note: R8169Desc::opts1 bits [13:0] encode RX buffer length (max 0x3FFF = 16383 B).
//       12 KiB (12288 = 0x3000) is page-aligned and fits strictly inside 0x3FFF!
static_assert(RealtekR8169Device::kSlotBytes <= 0x3FFFu, "Realtek RX slot must fit 14-bit opts1 length mask");

constexpr usize kDescPages = 5u;
constexpr usize kRxDescOff = 0u;
constexpr usize kTxDescOff = 4u * kPageSize;
constexpr usize kRxBufsOff = kDescPages * kPageSize;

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
constexpr usize kRegPhyar = 0x60u;
constexpr usize kRegPhyStatus = 0x6Cu;
constexpr usize kRegRms = 0xDAu;
constexpr usize kRegCpCmd = 0xE0u;
constexpr usize kRegIntrMitigate = 0xE2u;
constexpr usize kRegRdsarLo = 0xE4u;
constexpr usize kRegRdsarHi = 0xE8u;
constexpr usize kRegMtps = 0xECu;
constexpr usize kRegMisc = 0xF0u;
constexpr usize kRegIntMitiV2Rx0 = 0x0A00u;
constexpr usize kRegIntMitiV2Tx0 = 0x0A02u;

constexpr u32 kMiscRxdvGatedEn = 1u << 19;
// Base RX config: RX_EARLY_OFF(1<<11) | RX_DMA_BURST=unlimited(7<<8) | AB(1<<3) | APM(1<<1)
constexpr u32 kRxCfgBase = (1u << 11) | (7u << 8) | 0x0Au;
constexpr u32 kRxCfgAllMulti = 1u << 2;      // AM
constexpr u32 kRxCfg8168Std = 1u << 15;      // RX128_INT_EN (cleared on Jumbo per Linux rtl_jumbo_config)
constexpr u32 kTxCfgStd = (3u << 24) | (7u << 8) | (1u << 7); // IFG | TX_DMA_BURST | TXCFG_AUTO_FIFO
constexpr u32 kTxCfgJumbo8168 = (3u << 24) | (7u << 8);       // Clear TXCFG_AUTO_FIFO on 8168 Jumbo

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

// RTL8168 RX descriptor checksum status bits (valid when !m_is_8125 and CpCmd.RxChkSum enabled).
constexpr u32 kRx8168ProtoMask = 3u << 17;
constexpr u32 kRx8168ProtoTcp = 1u << 17;
constexpr u32 kRx8168ProtoUdp = 2u << 17;
constexpr u32 kRx8168IpFail = 1u << 16;
constexpr u32 kRx8168UdpFail = 1u << 15;
constexpr u32 kRx8168TcpFail = 1u << 14;

[[nodiscard]] Result<DmaBuffer> alloc_r8169_dma(PageBitmapAllocator& pages, usize page_count) noexcept {
    // RTL8168 (with CpCmd.PCIDAC) & RTL8125 support full 64-bit DMA physical addresses.
    auto r64 = DmaBuffer::alloc(pages, page_count, 1u, 0u);
    if (r64.is_ok()) return r64;
#if defined(KEEL_FREESTANDING)
    return DmaBuffer::alloc(pages, page_count, 1u, 0xFFFFFFFFULL);
#else
    return r64;
#endif
}

[[nodiscard]] bool rtl_mdio_write(GpuMmioIo& mmio, u8 reg, u16 val) noexcept {
    mmio.write32(kRegPhyar, 0x80000000u | (as<u32>(reg & 0x1Fu) << 16) | as<u32>(val));
    for (u32 i = 0u; i < 64u; ++i) {
        if ((mmio.read32(kRegPhyar) & 0x80000000u) == 0u) {
            mmio.udelay(20u);
            return true;
        }
        mmio.udelay(25u);
    }
    return false;
}

[[nodiscard]] bool rtl_mdio_read(GpuMmioIo& mmio, u8 reg, u16& out_val) noexcept {
    mmio.write32(kRegPhyar, as<u32>(reg & 0x1Fu) << 16);
    for (u32 i = 0u; i < 64u; ++i) {
        const u32 v = mmio.read32(kRegPhyar);
        if ((v & 0x80000000u) != 0u) {
            out_val = as<u16>(v & 0xFFFFu);
            mmio.udelay(20u);
            return true;
        }
        mmio.udelay(25u);
    }
    return false;
}

struct R8169Desc {
    u32 opts1;
    u32 opts2;
    u64 addr;
};
static_assert(sizeof(R8169Desc) == 16u, "R8169Desc must be 16 bytes");

} // namespace

void RealtekR8169Device::msi_isr_thunk(u32 /*irq_num*/, void* ctx) noexcept {
    if (auto* self = static_cast<RealtekR8169Device*>(ctx)) {
        self->handle_rx_irq();
    }
}

void RealtekR8169Device::handle_rx_irq() noexcept {
    if (m_mmio) {
        if (m_is_8125) {
            m_mmio->write32(kRegImr8125, 0u);
        } else {
            m_mmio->write16(kRegImr, 0u);
        }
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

void RealtekR8169Device::set_rx_wake_callback(NetRxWakeFn fn, void* ctx) noexcept {
    IrqSpinLockGuard lk(m_irq_cb_lock);
    m_wake_fn = fn;
    m_wake_ctx = ctx;
}

void RealtekR8169Device::arm_rx_irq() noexcept {
    if (!m_irq_enabled.load(MemoryOrder::Acquire)) return;
    bool pending = false;
    {
        LockGuard<Mutex> lk(m_rx_mu);
        if (!m_initialized || !m_mmio || !m_dma.is_valid()) return;
        // Linux NAPI ordering: unmask IMR -> flush PCIe posted write & dma_mb() -> re-check OWN bit.
        if (m_is_8125) {
            m_mmio->write32(kRegImr8125, as<u32>(kIsrRxClearMask));
        } else {
            m_mmio->write16(kRegImr, kIsrRxClearMask);
        }
        keel::discard(m_mmio->read8(kRegCmd));
        dma_mb();
        const auto* rx = reinterpret_cast<const R8169Desc*>(m_dma.virt() + kRxDescOff);
        if ((*static_cast<const volatile u32*>(&rx[m_rx_cur].opts1) & kDescOwn) == 0u) {
            if (m_is_8125) {
                m_mmio->write32(kRegImr8125, 0u);
            } else {
                m_mmio->write16(kRegImr, 0u);
            }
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

void RealtekR8169Device::append_diag(FixedString<64>& out) const noexcept {
    char buf[56]{};
    const u64 rx = m_rx_packets.load(MemoryOrder::Relaxed);
    const u64 tx = m_tx_packets.load(MemoryOrder::Relaxed);
    const u32 er = m_err_isr.load(MemoryOrder::Relaxed);
    if (er != 0u) {
        const usize n = format_buf(buf, sizeof(buf), " mtu:{} r:{} t:{} e:{:x}", m_mtu, rx, tx, er);
        out.append(StringRef(buf, n));
    } else {
        const usize n = format_buf(buf, sizeof(buf), " mtu:{} r:{} t:{}", m_mtu, rx, tx);
        out.append(StringRef(buf, n));
    }
}

NetDeviceStats RealtekR8169Device::stats() const noexcept {
    NetDeviceStats s{};
    s.rx_packets = m_rx_packets.load(MemoryOrder::Relaxed);
    s.tx_packets = m_tx_packets.load(MemoryOrder::Relaxed);
    s.rx_bytes = m_rx_bytes.load(MemoryOrder::Relaxed);
    s.tx_bytes = m_tx_bytes.load(MemoryOrder::Relaxed);
    s.rx_fifo_overruns = m_rx_fifo_overruns.load(MemoryOrder::Relaxed);
    s.rx_desc_overruns = m_rx_desc_overruns.load(MemoryOrder::Relaxed);
    s.rx_crc_errors = m_rx_crc_errors.load(MemoryOrder::Relaxed);
    s.irq_count = m_irq_count.load(MemoryOrder::Relaxed);
    return s;
}

bool RealtekR8169Device::is_link_up() const noexcept {
    if (!m_initialized || !m_mmio) return false;
    return (m_mmio->read8(kRegPhyStatus) & 0x02u) != 0u;
}

void RealtekR8169Device::disable_eee_and_enable_pause() noexcept {
    if (!m_mmio) return;
    // Probe MII BMCR (reg 0); if MDIO responds (non-synthetic MMIO), disable 802.3az EEE & advertise 802.3x PAUSE.
    u16 bmcr = 0u;
    if (!rtl_mdio_read(*m_mmio, 0u, bmcr)) return;

    bool restart_an = false;
    // Clear MMD 7.60 (100BASE-TX / 1000BASE-T EEE advertisement).
    if (rtl_mdio_write(*m_mmio, 13u, 0x0007u) &&
        rtl_mdio_write(*m_mmio, 14u, 0x003Cu) &&
        rtl_mdio_write(*m_mmio, 13u, 0x4007u)) {
        u16 eee_adv = 0u;
        if (rtl_mdio_read(*m_mmio, 14u, eee_adv) && eee_adv != 0u) {
            keel::discard(rtl_mdio_write(*m_mmio, 13u, 0x0007u));
            keel::discard(rtl_mdio_write(*m_mmio, 14u, 0x003Cu));
            keel::discard(rtl_mdio_write(*m_mmio, 13u, 0x4007u));
            keel::discard(rtl_mdio_write(*m_mmio, 14u, 0x0000u));
            restart_an = true;
        }
    }
    // On RTL8125/8126, also clear MMD 7.62 (2.5G/5G EEE advertisement).
    if (m_is_8125) {
        if (rtl_mdio_write(*m_mmio, 13u, 0x0007u) &&
            rtl_mdio_write(*m_mmio, 14u, 0x003Eu) &&
            rtl_mdio_write(*m_mmio, 13u, 0x4007u)) {
            u16 eee25 = 0u;
            if (rtl_mdio_read(*m_mmio, 14u, eee25) && eee25 != 0u) {
                keel::discard(rtl_mdio_write(*m_mmio, 13u, 0x0007u));
                keel::discard(rtl_mdio_write(*m_mmio, 14u, 0x003Eu));
                keel::discard(rtl_mdio_write(*m_mmio, 13u, 0x4007u));
                keel::discard(rtl_mdio_write(*m_mmio, 14u, 0x0000u));
                restart_an = true;
            }
        }
    }
    // Ensure IEEE 802.3x PAUSE + ASYM_PAUSE (bits 10 & 11 = 0x0C00) are advertised in MII reg 4.
    u16 adv = 0u;
    if (rtl_mdio_read(*m_mmio, 4u, adv) && (adv & 0x0C00u) != 0x0C00u) {
        keel::discard(rtl_mdio_write(*m_mmio, 4u, as<u16>(adv | 0x0C00u)));
        restart_an = true;
    }
    if (restart_an) {
        keel::discard(rtl_mdio_write(*m_mmio, 0u, as<u16>(bmcr | 0x1200u)));
    }
}

void RealtekR8169Device::apply_mtu_registers_locked() noexcept {
    if (!m_mmio) return;
    const bool jumbo = (m_mtu > kDefaultEthernetMtu);
    // RxMaxSize includes L2 header (14) + VLAN (4) + FCS (4) = mtu + 22 (clamped <= kSlotBytes).
    const u32 rms_val = ((m_mtu + 22u) <= as<u32>(kSlotBytes)) ? (m_mtu + 22u) : as<u32>(kSlotBytes);

    m_mmio->write8(kRegCfg9346, 0xC0u); // Unlock config registers
    m_mmio->write32(kRegMar0, m_all_multi ? 0xFFFFFFFFu : 0u);
    m_mmio->write32(kRegMar4, m_all_multi ? 0xFFFFFFFFu : 0u);
    m_mmio->write16(kRegRms, as<u16>(rms_val));
    if (m_is_8125) {
        m_mmio->write8(kRegMtps, 0x27u);
    } else {
        m_mmio->write8(kRegMtps, jumbo ? 0x24u : 0x3Bu);
    }

    // Program RCR / TCR while RE | TE are active (Realtek silicon ignores writes while disabled).
    m_mmio->write8(kRegCmd, 0x0Cu);
    keel::discard(m_mmio->read8(kRegCmd));
    u32 rxcfg = kRxCfgBase | (m_all_multi ? kRxCfgAllMulti : 0u);
    if (!m_is_8125 && !jumbo) {
        rxcfg |= kRxCfg8168Std;
    }
    const u32 txcfg = (!m_is_8125 && jumbo) ? kTxCfgJumbo8168 : kTxCfgStd;
    m_mmio->write32(kRegRxConfig, rxcfg);
    m_mmio->write32(kRegTxConfig, txcfg);
    m_mmio->write8(kRegCfg9346, 0x00u); // Lock config registers
    keel::discard(m_mmio->read8(kRegCmd));
}

Error RealtekR8169Device::set_mtu(u32 new_mtu) noexcept {
    if (new_mtu < kMinEthernetMtu || new_mtu > m_max_mtu) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    LockGuard<Mutex> tlk(m_tx_mu);
    LockGuard<Mutex> rlk(m_rx_mu);
    m_mtu = new_mtu;
    if (m_initialized && m_mmio) {
        apply_mtu_registers_locked();
    }
    return Error::ok();
}

Error RealtekR8169Device::set_all_multicast(bool enabled) noexcept {
    LockGuard<Mutex> rlk(m_rx_mu);
    m_all_multi = enabled;
    if (m_initialized && m_mmio) {
        apply_mtu_registers_locked();
    }
    return Error::ok();
}

Error RealtekR8169Device::init_mmio(PageBitmapAllocator& pages, GpuMmioIo& mmio, u16 device_id) noexcept {
    if (&mmio != &m_live_mmio) {
        shutdown();
    }
    m_mmio = &mmio;
    m_device_id = device_id;
    m_is_8125 = (device_id == 0x8125u || device_id == 0x8126u || device_id == 0x2600u || device_id == 0x3000u);
    m_max_mtu = realtek_r8169_max_mtu_for_device(device_id);
    if (m_mtu > m_max_mtu) {
        m_mtu = m_max_mtu;
    }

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
        auto dma_r = alloc_r8169_dma(pages, need_pages);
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

    mmio.write8(kRegCfg9346, 0xC0u);

    const u32 mac_lo = as<u32>(m_mac[0]) | (as<u32>(m_mac[1]) << 8) |
                       (as<u32>(m_mac[2]) << 16) | (as<u32>(m_mac[3]) << 24);
    const u32 mac_hi = as<u32>(m_mac[4]) | (as<u32>(m_mac[5]) << 8);
    mmio.write32(kRegMac4, mac_hi);
    keel::discard(mmio.read8(kRegCmd));
    mmio.write32(kRegMac0, mac_lo);
    keel::discard(mmio.read8(kRegCmd));

    // Disable interrupt coalescing timers & mask interrupts until NAPI arm_rx_irq().
    if (m_is_8125) {
        if (mmio.window_size() >= kRegIntMitiV2Tx0 + 2u) {
            mmio.write16(kRegIntMitiV2Rx0, 0u);
            mmio.write16(kRegIntMitiV2Tx0, 0u);
        }
        mmio.write32(kRegImr8125, 0u);
        mmio.write32(kRegIsr8125, 0xFFFFFFFFu);
    } else {
        mmio.write16(kRegIntrMitigate, 0u);
        mmio.write16(kRegImr, 0u);
        mmio.write16(kRegIsr, 0xFFFFu);
    }

    disable_eee_and_enable_pause();

    auto* rx = reinterpret_cast<R8169Desc*>(m_dma.virt() + kRxDescOff);
    auto* tx = reinterpret_cast<R8169Desc*>(m_dma.virt() + kTxDescOff);
    for (usize i = 0u; i < m_rx_ring_count; ++i) {
        rx[i].addr = m_dma.phys() + as<u64>(kRxBufsOff + i * kSlotBytes);
        rx[i].opts2 = 0u;
        rx[i].opts1 = kDescOwn | as<u32>(kSlotBytes) | ((i + 1u == m_rx_ring_count) ? kDescEor : 0u);
    }
    for (usize i = 0u; i < m_tx_ring_count; ++i) {
        tx[i].addr = m_dma.phys() + as<u64>(m_tx_bufs_off + i * kSlotBytes);
        tx[i].opts2 = 0u;
        tx[i].opts1 = (i + 1u == m_tx_ring_count) ? kDescEor : 0u;
    }
    dma_wmb();

    // Program C+ Command Register (0xE0): enable hardware RX checksum offload (0x0020) and PCIDAC for >4 GiB DMA.
    u16 cpcmd = mmio.read16(kRegCpCmd);
    cpcmd = as<u16>((cpcmd & ~u16{0xCC63u}) | u16{0x0020u}); // Clear RxVlan|INTT_MASK, set RxChkSum(0x20)
    if (!m_is_8125) {
        cpcmd = as<u16>(cpcmd | u16{0x2088u}); // Normal_mode | PktCntrDisable | PCIMulRW
        if ((m_dma.phys() + as<u64>(m_dma.size_bytes())) > 0x100000000ULL) {
            cpcmd = as<u16>(cpcmd | u16{0x0010u}); // PCIDAC (>4 GiB 64-bit DMA)
        }
    }
    mmio.write16(kRegCpCmd, cpcmd);
    keel::discard(mmio.read16(kRegCpCmd));

    const u64 rdb = m_dma.phys() + as<u64>(kRxDescOff);
    const u64 tdb = m_dma.phys() + as<u64>(kTxDescOff);
    mmio.write32(kRegTnpdsHi, as<u32>(tdb >> 32));
    mmio.write32(kRegTnpdsLo, as<u32>(tdb & 0xFFFFFFFFULL));
    mmio.write32(kRegRdsarHi, as<u32>(rdb >> 32));
    mmio.write32(kRegRdsarLo, as<u32>(rdb & 0xFFFFFFFFULL));

    // Clear RXDV_GATED_EN (bit 19) left latched by hardware reset on RTL8111G/H, RTL8168H, and RTL8125.
    mmio.write32(kRegMisc, mmio.read32(kRegMisc) & ~kMiscRxdvGatedEn);

    apply_mtu_registers_locked();

    m_rx_cur = 0u;
    m_tx_tail = 0u;
    m_rx_packets.store(0u, MemoryOrder::Relaxed);
    m_tx_packets.store(0u, MemoryOrder::Relaxed);
    m_rx_bytes.store(0u, MemoryOrder::Relaxed);
    m_tx_bytes.store(0u, MemoryOrder::Relaxed);
    m_rx_fifo_overruns.store(0u, MemoryOrder::Relaxed);
    m_rx_desc_overruns.store(0u, MemoryOrder::Relaxed);
    m_rx_crc_errors.store(0u, MemoryOrder::Relaxed);
    m_irq_count.store(0u, MemoryOrder::Relaxed);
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

    const u64 raw_size = (bar->size == 0u) ? 0x1000ULL : bar->size;
    const usize span = as<usize>((raw_size > 0x4000u) ? 0x4000u : raw_size);
    auto r = mmu_map_mmio(bar->phys_addr, span);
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
    if (bus.enable_msi_or_msix(dev, &RealtekR8169Device::msi_isr_thunk, this, rt_cpu, msi).is_ok()) {
        m_irq_pci = &bus;
        m_msi_handle = msi;
        m_irq_enabled.store(true, MemoryOrder::Release);
        arm_rx_irq();
    }
    return Error::ok();
}
#endif

void RealtekR8169Device::shutdown() noexcept {
    m_irq_enabled.store(false, MemoryOrder::Release);
    if (m_msi_handle.active && m_irq_pci) {
        m_irq_pci->disable_msi_or_msix(m_msi_handle);
    }
    m_irq_pci = nullptr;
    m_msi_handle = {};

    LockGuard<Mutex> tlk(m_tx_mu);
    LockGuard<Mutex> rlk(m_rx_mu);
    if (m_mmio && m_initialized) {
        if (m_is_8125) {
            m_mmio->write32(kRegImr8125, 0u);
        } else {
            m_mmio->write16(kRegImr, 0u);
        }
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
    m_rx_ring_count = 0u;
    m_tx_ring_count = 0u;
    m_tx_bufs_off = 0u;
    m_resync_ticks = 0u;
    m_is_8125 = false;
    m_initialized = false;
}

Error RealtekR8169Device::send_frame(ByteRef frame) noexcept {
    LockGuard<Mutex> lk(m_tx_mu);
    const usize max_wire = max_eth_frame_for_mtu(m_mtu);
    if (!m_initialized || !m_mmio || frame.empty() || frame.size() > max_wire || frame.size() > kSlotBytes) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    auto* tx = reinterpret_cast<R8169Desc*>(m_dma.virt() + kTxDescOff);
    const usize idx = as<usize>(m_tx_tail) % m_tx_ring_count;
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
    u8* dst = m_dma.virt() + m_tx_bufs_off + idx * kSlotBytes;
    const usize wire_len = (frame.size() < 60u) ? 60u : frame.size();
    mem_copy(dst, frame.data(), frame.size());
    if (wire_len > frame.size()) {
        mem_zero(dst + frame.size(), wire_len - frame.size());
    }
    const u32 eor = (idx + 1u == m_tx_ring_count) ? kDescEor : 0u;
    *static_cast<volatile u32*>(&tx[idx].opts2) = 0u;
    dma_wmb();
    *static_cast<volatile u32*>(&tx[idx].opts1) = kDescOwn | kDescFs | kDescLs | eor | as<u32>(wire_len);
    dma_wmb();
    m_tx_tail = as<u32>((idx + 1u) % m_tx_ring_count);
    m_mmio->write8(m_is_8125 ? kRegTpPoll8125 : kRegTpPoll8168, m_is_8125 ? 0x01u : 0x40u);
    keel::discard(m_mmio->read8(kRegCmd));
    m_tx_packets.fetch_add(1u, MemoryOrder::Relaxed);
    m_tx_bytes.fetch_add(as<u64>(frame.size()), MemoryOrder::Relaxed);
    return Error::ok();
}

usize RealtekR8169Device::poll_rx_meta(FunctionRef<void(const NetRxFrame&)> on_frame,
                                       usize budget) noexcept {
    if (budget == 0u) return 0u;
    LockGuard<Mutex> lk(m_rx_mu);
    if (!m_initialized || !m_mmio) return 0u;

    auto* rx = reinterpret_cast<R8169Desc*>(m_dma.virt() + kRxDescOff);
    // Self-resync if m_rx_cur points at an OWN=1 slot while hardware wrote to a later slot.
    if ((*static_cast<const volatile u32*>(&rx[m_rx_cur].opts1) & kDescOwn) != 0u) {
        bool found_other = false;
        for (usize step = 1u; step < m_rx_ring_count; ++step) {
            const usize cand = (as<usize>(m_rx_cur) + step) % m_rx_ring_count;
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

    const usize max_wire_with_fcs = max_eth_frame_for_mtu(m_mtu) + kEthernetFcsBytes;
    usize delivered = 0u;
    usize scanned = 0u;
    while (delivered < budget && scanned < m_rx_ring_count) {
        ++scanned;
        const usize idx = as<usize>(m_rx_cur);
        const u32 flags = *static_cast<const volatile u32*>(&rx[idx].opts1);
        if ((flags & kDescOwn) != 0u) break;
        dma_rmb();
        const usize len = as<usize>(flags & 0x3FFFu);
        if ((flags & kRxDescRes) != 0u) {
            m_rx_crc_errors.fetch_add(1u, MemoryOrder::Relaxed);
        } else if ((flags & (kDescFs | kDescLs)) == (kDescFs | kDescLs) &&
                   len > 4u && len <= max_wire_with_fcs && len <= kSlotBytes) {
            bool l3_ok = false;
            bool l4_ok = false;
            if (!m_is_8125) {
                const u32 proto = flags & kRx8168ProtoMask;
                if (proto != 0u && (flags & kRx8168IpFail) == 0u) {
                    l3_ok = true;
                    if (proto == kRx8168ProtoTcp && (flags & kRx8168TcpFail) == 0u) l4_ok = true;
                    else if (proto == kRx8168ProtoUdp && (flags & kRx8168UdpFail) == 0u) l4_ok = true;
                }
            }
            const usize payload_len = len - 4u; // strip 4-byte FCS
            const ByteRef view(m_dma.virt() + kRxBufsOff + idx * kSlotBytes, payload_len);
            if (on_frame) {
                on_frame(NetRxFrame{view, l3_ok, l4_ok});
            }
            ++delivered;
            m_rx_packets.fetch_add(1u, MemoryOrder::Relaxed);
            m_rx_bytes.fetch_add(as<u64>(payload_len), MemoryOrder::Relaxed);
        }
        const u32 eor = (idx + 1u == m_rx_ring_count) ? kDescEor : 0u;
        *static_cast<volatile u32*>(&rx[idx].opts2) = 0u;
        dma_wmb();
        *static_cast<volatile u32*>(&rx[idx].opts1) = kDescOwn | eor | as<u32>(kSlotBytes);
        dma_wmb();
        m_rx_cur = as<u32>((idx + 1u) % m_rx_ring_count);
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
        if ((err_isr & as<u32>(kIsrRxFifoOvf)) != 0u) {
            m_rx_fifo_overruns.fetch_add(1u, MemoryOrder::Relaxed);
        }
        if ((err_isr & as<u32>(kIsrRxDescUnavail)) != 0u) {
            m_rx_desc_overruns.fetch_add(1u, MemoryOrder::Relaxed);
        }
        if ((m_mmio->read8(kRegCmd) & 0x0Cu) != 0x0Cu) {
            m_mmio->write8(kRegCmd, 0x0Cu);
        }
    }
    return delivered;
}

usize RealtekR8169Device::poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept {
    return poll_rx_meta(
        [&](const NetRxFrame& f) {
            if (on_frame) on_frame(f.bytes);
        },
        Limits<usize>::kMax
    );
}

} // namespace cmdeck
