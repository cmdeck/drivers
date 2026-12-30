#include "cmdeck/drivers/e1000.h"
#include "cmdeck/kernel/arch.h"
#include "cmdeck/kernel/mmu.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

#if defined(KEEL_FREESTANDING)

namespace {

// Descriptor layout:
//   Pages 0..1: up to 512 x 16B RX descriptors (8 KiB)
//   Page  2:    up to 128 x 16B TX descriptors (2 KiB)
//   Page  3+:   RX 16 KiB buffers followed by TX 16 KiB buffers
constexpr usize kDescPages = 3u;
constexpr usize kRxDescOff = 0u;
constexpr usize kTxDescOff = 2u * kPageSize;
constexpr usize kRxBufsOff = kDescPages * kPageSize;

// Register offsets.
constexpr usize kRegCtrl = 0x0000u;
constexpr usize kRegStatus = 0x0008u;
constexpr usize kRegEerd = 0x0014u;
constexpr usize kRegFcal = 0x0028u;
constexpr usize kRegFcah = 0x002Cu;
constexpr usize kRegFct = 0x0030u;
constexpr usize kRegIcr = 0x00C0u;
constexpr usize kRegItr = 0x00C4u;
constexpr usize kRegImc = 0x00D8u;
constexpr usize kRegRctl = 0x0100u;
constexpr usize kRegFcttv = 0x0170u;
constexpr usize kRegTctl = 0x0400u;
constexpr usize kRegTipg = 0x0410u;
constexpr usize kRegPba = 0x1000u;
constexpr usize kRegFcrtl = 0x2160u;
constexpr usize kRegFcrth = 0x2168u;
constexpr usize kRegRdbal = 0x2800u;
constexpr usize kRegRdbah = 0x2804u;
constexpr usize kRegRdlen = 0x2808u;
constexpr usize kRegRdh = 0x2810u;
constexpr usize kRegRdt = 0x2818u;
constexpr usize kRegRdtr = 0x2820u;
constexpr usize kRegRadv = 0x282Cu;
constexpr usize kRegTdbal = 0x3800u;
constexpr usize kRegTdbah = 0x3804u;
constexpr usize kRegTdlen = 0x3808u;
constexpr usize kRegTdh = 0x3810u;
constexpr usize kRegTdt = 0x3818u;
constexpr usize kRegTidv = 0x3820u;
constexpr usize kRegTadv = 0x382Cu;
constexpr usize kRegCrcerrs = 0x4000u;
constexpr usize kRegMpc = 0x4010u;
constexpr usize kRegRxcsum = 0x5000u;
constexpr usize kRegMta = 0x5200u;
constexpr usize kRegRal0 = 0x5400u;
constexpr usize kRegRah0 = 0x5404u;

struct E1000RxDesc {
    u64 addr;
    u16 length;
    u16 checksum;
    u8 status;
    u8 errors;
    u16 special;
};
static_assert(sizeof(E1000RxDesc) == 16u, "E1000RxDesc must be 16 bytes");

struct E1000TxDesc {
    u64 addr;
    u16 length;
    u8 cso;
    u8 cmd;
    u8 status;
    u8 css;
    u16 special;
};
static_assert(sizeof(E1000TxDesc) == 16u, "E1000TxDesc must be 16 bytes");

[[nodiscard]] bool is_valid_mac(const MacAddr& m) noexcept {
    bool all_zero = true;
    bool all_ff = true;
    for (usize i = 0u; i < 6u; ++i) {
        if (m[i] != 0x00u) all_zero = false;
        if (m[i] != 0xFFu) all_ff = false;
    }
    return !all_zero && !all_ff;
}

} // namespace

E1000Device::~E1000Device() noexcept {
    shutdown();
}

u32 E1000Device::reg32(usize off) const noexcept {
    return *reinterpret_cast<const volatile u32*>(m_mmio + off);
}

bool E1000Device::is_link_up() const noexcept {
    if (!m_mmio || !m_initialized) return false;
    return (reg32(kRegStatus) & 0x02u) != 0u;
}

void E1000Device::write_reg32(usize off, u32 val) const noexcept {
    *reinterpret_cast<volatile u32*>(m_mmio + off) = val;
}

bool E1000Device::read_eeprom_word(u16 word_addr, bool is_e1000e, u16& out) const noexcept {
    auto try_eerd = [&](bool e1000e_fmt) noexcept -> bool {
        if (e1000e_fmt) {
            write_reg32(kRegEerd, (as<u32>(word_addr) << 2) | 1u);
            for (u32 i = 0u; i < 20000u; ++i) {
                const u32 v = reg32(kRegEerd);
                if ((v & (1u << 1)) != 0u) {
                    out = as<u16>(v >> 16);
                    return true;
                }
                cpu_relax();
            }
            return false;
        }
        write_reg32(kRegEerd, (as<u32>(word_addr) << 8) | 1u);
        for (u32 i = 0u; i < 20000u; ++i) {
            const u32 v = reg32(kRegEerd);
            if ((v & (1u << 4)) != 0u) {
                out = as<u16>(v >> 16);
                return true;
            }
            cpu_relax();
        }
        return false;
    };
    return try_eerd(is_e1000e) || try_eerd(!is_e1000e);
}

void E1000Device::apply_rx_config_locked() noexcept {
    if (!m_mmio) return;
    // RCTL: EN(1<<1) | BAM(1<<15) | BSIZE=01b(1<<16) | BSEX(1<<25) | SECRC(1<<26) -> 16 KiB single-descriptor buffer
    u32 rctl = (1u << 1) | (1u << 15) | (1u << 16) | (1u << 25) | (1u << 26);
    if (m_mtu > kDefaultEthernetMtu) {
        rctl |= (1u << 5); // LPE (Long Packet Enable)
    }
    if (m_all_multi) {
        rctl |= (1u << 4); // MPE (Multicast Promiscuous Enable)
    }
    write_reg32(kRegRctl, rctl);
}

Error E1000Device::set_mtu(u32 new_mtu) noexcept {
    if (new_mtu < kMinEthernetMtu || new_mtu > max_mtu()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    LockGuard<Mutex> tx_lk(m_tx_mu);
    LockGuard<Mutex> rx_lk(m_rx_mu);
    m_mtu = new_mtu;
    if (m_initialized && m_mmio) {
        apply_rx_config_locked();
    }
    return Error::ok();
}

Error E1000Device::set_all_multicast(bool enabled) noexcept {
    LockGuard<Mutex> rx_lk(m_rx_mu);
    m_all_multi = enabled;
    if (m_initialized && m_mmio) {
        apply_rx_config_locked();
    }
    return Error::ok();
}

NetDeviceStats E1000Device::stats() const noexcept {
    NetDeviceStats s{};
    s.rx_packets = m_rx_packets.load(MemoryOrder::Relaxed);
    s.tx_packets = m_tx_packets.load(MemoryOrder::Relaxed);
    s.rx_bytes = m_rx_bytes.load(MemoryOrder::Relaxed);
    s.tx_bytes = m_tx_bytes.load(MemoryOrder::Relaxed);
    s.rx_fifo_overruns = m_rx_fifo_overruns.load(MemoryOrder::Relaxed);
    s.rx_crc_errors = m_rx_crc_errors.load(MemoryOrder::Relaxed);
    return s;
}

void E1000Device::shutdown() noexcept {
    LockGuard<Mutex> tx_lk(m_tx_mu);
    LockGuard<Mutex> rx_lk(m_rx_mu);
    if (m_mmio && m_initialized) {
        write_reg32(kRegRctl, 0u);
        write_reg32(kRegTctl, 0u);
        write_reg32(kRegImc, 0xFFFFFFFFu);
        keel::discard(reg32(kRegIcr));
    }
    m_dma.reset();
    m_mmio = nullptr;
    m_rx_ring_count = 0u;
    m_tx_ring_count = 0u;
    m_tx_bufs_off = 0u;
    m_rx_cur = 0u;
    m_tx_tail = 0u;
    m_rx_discard_until_eop = false;
    m_initialized = false;
}

Error E1000Device::init_pci(PageBitmapAllocator& pages, PcieBus& bus, const PcieDeviceInfo& dev) noexcept {
    shutdown();
    LockGuard<Mutex> tx_lk(m_tx_mu);
    LockGuard<Mutex> rx_lk(m_rx_mu);

    const bool known_id = (dev.device_id == 0x100Eu || dev.device_id == 0x100Fu ||
                           dev.device_id == 0x1004u || dev.device_id == 0x100Cu ||
                           dev.device_id == 0x100Du || dev.device_id == 0x107Cu ||
                           dev.device_id == 0x10D3u);
    if (dev.vendor_id != 0x8086u || !known_id) {
        return Error{ErrorCode::NotFound, 0};
    }
    if (!dev.bars[0].is_mmio || dev.bars[0].phys_addr == 0u || dev.bars[0].size < 0x4000u) {
        return Error{ErrorCode::IoError, 0};
    }

    bus.enable_bus_master_mmio(dev.bdf);

    const usize map_len = (dev.bars[0].size > 0x20000ULL) ? 0x20000u : as<usize>(dev.bars[0].size);
    auto map_res = mmu_map_mmio(dev.bars[0].phys_addr, map_len);
    if (map_res.is_err()) {
        return map_res.error();
    }
    m_mmio = static_cast<u8*>(map_res.value());

    // Mask interrupts & perform software reset.
    write_reg32(kRegImc, 0xFFFFFFFFu);
    keel::discard(reg32(kRegIcr));
    write_reg32(kRegCtrl, reg32(kRegCtrl) | (1u << 26));
    sleep_us(5000u);
    for (u32 i = 0u; i < 1000000u; ++i) {
        if ((reg32(kRegCtrl) & (1u << 26)) == 0u) break;
        cpu_relax();
    }
    write_reg32(kRegImc, 0xFFFFFFFFu);
    keel::discard(reg32(kRegIcr));

    // Zero all interrupt moderation and packet delay timers.
    write_reg32(kRegItr, 0u);
    write_reg32(kRegRdtr, 0u);
    write_reg32(kRegRadv, 0u);
    write_reg32(kRegTidv, 0u);
    write_reg32(kRegTadv, 0u);

    // Split internal 64 KiB PBA evenly (32 KiB RX / 32 KiB TX) so Jumbo TX frames never underflow FIFO.
    write_reg32(kRegPba, 0x00200020u);

    // Configure IEEE 802.3x PAUSE flow control & Set Link Up (SLU | ASDE | RFCE | TFCE).
    write_reg32(kRegFcal, 0x00C28001u);
    write_reg32(kRegFcah, 0x00000100u);
    write_reg32(kRegFct, 0x00008808u);
    write_reg32(kRegFcttv, 0x0000FFFFu);
    write_reg32(kRegFcrtl, 0x00002000u | (1u << 31));
    write_reg32(kRegFcrth, 0x00004000u);

    u32 ctrl = reg32(kRegCtrl);
    ctrl |= (1u << 6) | (1u << 5) | (1u << 27) | (1u << 28);
    ctrl &= ~((1u << 3) | (1u << 31));
    write_reg32(kRegCtrl, ctrl);

    MacAddr mac{};
    const u32 ral0 = reg32(kRegRal0);
    const u32 rah0 = reg32(kRegRah0);
    mac[0] = as<u8>(ral0 & 0xFFu);
    mac[1] = as<u8>((ral0 >> 8) & 0xFFu);
    mac[2] = as<u8>((ral0 >> 16) & 0xFFu);
    mac[3] = as<u8>((ral0 >> 24) & 0xFFu);
    mac[4] = as<u8>(rah0 & 0xFFu);
    mac[5] = as<u8>((rah0 >> 8) & 0xFFu);

    if (!is_valid_mac(mac)) {
        const bool is_e1000e = (dev.device_id == 0x10D3u);
        u16 w0 = 0u, w1 = 0u, w2 = 0u;
        if (!read_eeprom_word(0u, is_e1000e, w0) ||
            !read_eeprom_word(1u, is_e1000e, w1) ||
            !read_eeprom_word(2u, is_e1000e, w2)) {
            m_mmio = nullptr;
            return Error{ErrorCode::IoError, 0};
        }
        mac[0] = as<u8>(w0 & 0xFFu);
        mac[1] = as<u8>(w0 >> 8);
        mac[2] = as<u8>(w1 & 0xFFu);
        mac[3] = as<u8>(w1 >> 8);
        mac[4] = as<u8>(w2 & 0xFFu);
        mac[5] = as<u8>(w2 >> 8);
    }

    const u32 new_ral = as<u32>(mac[0]) | (as<u32>(mac[1]) << 8) |
                        (as<u32>(mac[2]) << 16) | (as<u32>(mac[3]) << 24);
    const u32 new_rah = as<u32>(mac[4]) | (as<u32>(mac[5]) << 8) | (1u << 31);
    write_reg32(kRegRal0, new_ral);
    write_reg32(kRegRah0, new_rah);

    for (usize i = 0u; i < 128u; ++i) {
        write_reg32(kRegMta + i * 4u, 0xFFFFFFFFu);
    }

    // Tiered 16 KiB-per-slot DMA allocation (512/128 -> 128/32 -> 32/16).
    struct RingTier { usize rx; usize tx; };
    static constexpr RingTier kTiers[3] = {
        {512u, 128u},
        {128u, 32u},
        {32u, 16u},
    };
    constexpr usize kPagesPerSlot = kSlotBytes / kPageSize;
    bool got_dma = false;
    for (const RingTier& tier : kTiers) {
        const usize need_pages = kDescPages + (tier.rx + tier.tx) * kPagesPerSlot;
        auto dma_res = DmaBuffer::alloc(pages, need_pages, 1u, 0u);
        if (dma_res.is_ok()) {
            m_dma = keel::move(dma_res.value());
            m_rx_ring_count = tier.rx;
            m_tx_ring_count = tier.tx;
            m_tx_bufs_off = kRxBufsOff + tier.rx * kSlotBytes;
            got_dma = true;
            break;
        }
    }
    if (!got_dma) {
        m_mmio = nullptr;
        return Error{ErrorCode::OutOfRange, 0};
    }

    u8* base = m_dma.virt();
    const u64 base_pa = m_dma.phys();
    auto* rx_descs = reinterpret_cast<E1000RxDesc*>(base + kRxDescOff);
    auto* tx_descs = reinterpret_cast<E1000TxDesc*>(base + kTxDescOff);

    for (usize i = 0u; i < m_rx_ring_count; ++i) {
        rx_descs[i] = E1000RxDesc{};
        rx_descs[i].addr = base_pa + as<u64>(kRxBufsOff + i * kSlotBytes);
    }
    for (usize i = 0u; i < m_tx_ring_count; ++i) {
        tx_descs[i] = E1000TxDesc{};
        tx_descs[i].addr = base_pa + as<u64>(m_tx_bufs_off + i * kSlotBytes);
        tx_descs[i].status = 1u; // DD
    }
    dma_wmb();

    write_reg32(kRegRxcsum, (1u << 8) | (1u << 9)); // IPOFL | TUOFL

    const u64 rx_pa = base_pa + as<u64>(kRxDescOff);
    write_reg32(kRegRdbal, as<u32>(rx_pa & 0xFFFFFFFFULL));
    write_reg32(kRegRdbah, as<u32>(rx_pa >> 32));
    write_reg32(kRegRdlen, as<u32>(m_rx_ring_count * sizeof(E1000RxDesc)));
    write_reg32(kRegRdh, 0u);
    write_reg32(kRegRdt, as<u32>(m_rx_ring_count - 1u));
    apply_rx_config_locked();

    const u64 tx_pa = base_pa + as<u64>(kTxDescOff);
    write_reg32(kRegTdbal, as<u32>(tx_pa & 0xFFFFFFFFULL));
    write_reg32(kRegTdbah, as<u32>(tx_pa >> 32));
    write_reg32(kRegTdlen, as<u32>(m_tx_ring_count * sizeof(E1000TxDesc)));
    write_reg32(kRegTdh, 0u);
    write_reg32(kRegTdt, 0u);
    write_reg32(kRegTipg, 0x0060200Au);
    write_reg32(kRegTctl, (1u << 1) | (1u << 3) | (15u << 4) | (64u << 12));

    m_mac = mac;
    m_rx_cur = 0u;
    m_tx_tail = 0u;
    m_rx_discard_until_eop = false;
    m_rx_packets.store(0u, MemoryOrder::Relaxed);
    m_tx_packets.store(0u, MemoryOrder::Relaxed);
    m_rx_bytes.store(0u, MemoryOrder::Relaxed);
    m_tx_bytes.store(0u, MemoryOrder::Relaxed);
    m_rx_fifo_overruns.store(0u, MemoryOrder::Relaxed);
    m_rx_crc_errors.store(0u, MemoryOrder::Relaxed);
    m_initialized = true;
    return Error::ok();
}

Error E1000Device::send_frame(ByteRef frame) noexcept {
    LockGuard<Mutex> tx_lk(m_tx_mu);
    const usize max_wire = max_eth_frame_for_mtu(m_mtu);
    if (!m_initialized || !m_mmio || !m_dma.is_valid() || frame.size() < 14u || frame.size() > max_wire) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    u8* base = m_dma.virt();
    auto* tx_descs = reinterpret_cast<E1000TxDesc*>(base + kTxDescOff);
    const usize idx = as<usize>(m_tx_tail) % m_tx_ring_count;
    E1000TxDesc& d = tx_descs[idx];

    bool ready = false;
    for (u32 spin = 0u; spin < 500000u; ++spin) {
        if ((*static_cast<const volatile u8*>(&d.status) & 1u) != 0u) {
            ready = true;
            break;
        }
        cpu_relax();
    }
    if (!ready) {
        return Error{ErrorCode::WouldBlock, 0};
    }

    u8* tx_buf = base + m_tx_bufs_off + idx * kSlotBytes;
    const usize wire_len = (frame.size() < 60u) ? 60u : frame.size();
    mem_copy(tx_buf, frame.data(), frame.size());
    if (wire_len > frame.size()) {
        mem_zero(tx_buf + frame.size(), wire_len - frame.size());
    }
    d.addr = m_dma.phys() + as<u64>(m_tx_bufs_off + idx * kSlotBytes);
    d.length = as<u16>(wire_len);
    d.cso = 0u;
    d.cmd = 0x0Bu; // EOP | IFCS | RS
    d.status = 0u;
    d.css = 0u;
    d.special = 0u;
    dma_wmb();

    m_tx_tail = as<u32>((idx + 1u) % m_tx_ring_count);
    write_reg32(kRegTdt, m_tx_tail);
    m_tx_packets.fetch_add(1u, MemoryOrder::Relaxed);
    m_tx_bytes.fetch_add(as<u64>(frame.size()), MemoryOrder::Relaxed);
    return Error::ok();
}

usize E1000Device::poll_rx_meta(FunctionRef<void(const NetRxFrame&)> on_frame,
                                usize budget) noexcept {
    if (budget == 0u) return 0u;
    LockGuard<Mutex> rx_lk(m_rx_mu);
    if (!m_initialized || !m_mmio || !m_dma.is_valid()) return 0u;

    const u32 mpc = reg32(kRegMpc);
    if (mpc != 0u) m_rx_fifo_overruns.fetch_add(as<u64>(mpc), MemoryOrder::Relaxed);
    const u32 crc_e = reg32(kRegCrcerrs);
    if (crc_e != 0u) m_rx_crc_errors.fetch_add(as<u64>(crc_e), MemoryOrder::Relaxed);

    u8* base = m_dma.virt();
    auto* rx_descs = reinterpret_cast<E1000RxDesc*>(base + kRxDescOff);
    const usize max_wire = max_eth_frame_for_mtu(m_mtu);
    usize delivered = 0u;
    usize scanned = 0u;
    bool any_recycled = false;
    u32 last_recycled_idx = 0u;
    while (delivered < budget && scanned < m_rx_ring_count) {
        ++scanned;
        const usize cur = as<usize>(m_rx_cur);
        E1000RxDesc& d = rx_descs[cur];
        const u8 status = *static_cast<const volatile u8*>(&d.status);
        if ((status & 1u) == 0u) break;
        dma_rmb();
        const u8 errors = d.errors;
        const usize len = as<usize>(d.length);
        const bool is_eop = (status & 2u) != 0u;
        if (m_rx_discard_until_eop) {
            if (is_eop) m_rx_discard_until_eop = false;
        } else if (!is_eop) {
            m_rx_discard_until_eop = true;
        } else if ((errors & 0x1Fu) != 0u) {
            m_rx_crc_errors.fetch_add(1u, MemoryOrder::Relaxed);
        } else if (len >= 14u && len <= max_wire && len <= kSlotBytes) {
            const bool l3_ok = ((status & 0x40u) != 0u) && ((errors & 0x40u) == 0u);
            const bool l4_ok = ((status & 0x20u) != 0u) && ((errors & 0x20u) == 0u);
            const u8* rx_buf = base + kRxBufsOff + cur * kSlotBytes;
            if (on_frame) {
                on_frame(NetRxFrame{ByteRef(rx_buf, len), l3_ok, l4_ok});
            }
            ++delivered;
            m_rx_packets.fetch_add(1u, MemoryOrder::Relaxed);
            m_rx_bytes.fetch_add(as<u64>(len), MemoryOrder::Relaxed);
        }
        d.status = 0u;
        d.errors = 0u;
        d.length = 0u;
        any_recycled = true;
        last_recycled_idx = as<u32>(cur);
        m_rx_cur = as<u32>((cur + 1u) % m_rx_ring_count);
    }
    if (any_recycled) {
        dma_wmb();
        write_reg32(kRegRdt, last_recycled_idx);
    }
    return delivered;
}

usize E1000Device::poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept {
    return poll_rx_meta(
        [&](const NetRxFrame& f) {
            if (on_frame) on_frame(f.bytes);
        },
        Limits<usize>::kMax
    );
}

#else // !KEEL_FREESTANDING

E1000Device::~E1000Device() noexcept = default;
void E1000Device::shutdown() noexcept {}
bool E1000Device::is_link_up() const noexcept { return false; }
Error E1000Device::set_mtu(u32 new_mtu) noexcept {
    if (new_mtu < kMinEthernetMtu || new_mtu > max_mtu()) return Error{ErrorCode::InvalidArgument, 0};
    m_mtu = new_mtu;
    return Error::ok();
}
Error E1000Device::set_all_multicast(bool) noexcept { return Error::ok(); }
NetDeviceStats E1000Device::stats() const noexcept { return {}; }
Error E1000Device::send_frame(ByteRef) noexcept { return Error{ErrorCode::NotSupported, 0}; }
usize E1000Device::poll_rx(FunctionRef<void(ByteRef)>) noexcept { return 0u; }
usize E1000Device::poll_rx_meta(FunctionRef<void(const NetRxFrame&)>, usize) noexcept { return 0u; }

#endif // KEEL_FREESTANDING

} // namespace cmdeck
