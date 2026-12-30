#pragma once
#include "cmdeck/abi/prelude.h"

#include "keel/atomic.h"
#include "cmdeck/kernel/dma.h"
#include "cmdeck/kernel/net_device.h"
#include "cmdeck/kernel/page_alloc.h"
#include "cmdeck/kernel/pcie.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/sync.h"

namespace cmdeck {

// PCIe Intel Gigabit Ethernet driver (82540EM / 82544GC / 82545EM / 82574L e1000)
// with 16 KiB single-descriptor Jumbo support (MTU up to 9000), async TX ring, and ITR=0.
class E1000Device final : public NetDevice {
public:
    static constexpr usize kSlotBytes = 16384u;

    E1000Device() noexcept = default;
    ~E1000Device() noexcept override;

    E1000Device(const E1000Device&) = delete;
    E1000Device& operator=(const E1000Device&) = delete;
    E1000Device(E1000Device&&) = delete;
    E1000Device& operator=(E1000Device&&) = delete;

#if defined(KEEL_FREESTANDING)
    [[nodiscard]] Error init_pci(PageBitmapAllocator& pages, PcieBus& bus, const PcieDeviceInfo& dev) noexcept;
#endif

    [[nodiscard]] MacAddr mac_addr() const noexcept override { return m_mac; }
    [[nodiscard]] u32 mtu() const noexcept override { return m_mtu; }
    [[nodiscard]] u32 max_mtu() const noexcept override { return kJumboEthernetMtu; }
    [[nodiscard]] Error set_mtu(u32 new_mtu) noexcept override;
    [[nodiscard]] Error set_all_multicast(bool enabled) noexcept override;
    [[nodiscard]] bool is_link_up() const noexcept override;
    [[nodiscard]] StringRef driver_name() const noexcept override { return "intel-e1000"; }
    [[nodiscard]] NetDeviceStats stats() const noexcept override;

    [[nodiscard]] Error send_frame(ByteRef frame) noexcept override;
    [[nodiscard]] usize poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept override;
    [[nodiscard]] usize poll_rx_meta(FunctionRef<void(const NetRxFrame&)> on_frame,
                                     usize budget) noexcept override;

    void shutdown() noexcept;

private:
#if defined(KEEL_FREESTANDING)
    [[nodiscard]] u32 reg32(usize off) const noexcept;
    void write_reg32(usize off, u32 val) const noexcept;
    [[nodiscard]] bool read_eeprom_word(u16 word_addr, bool is_e1000e, u16& out) const noexcept;
    void apply_rx_config_locked() noexcept;

    Mutex m_tx_mu{};
    Mutex m_rx_mu{};
    u8* m_mmio = nullptr;
    MacAddr m_mac{};
    u32 m_mtu = kDefaultEthernetMtu;
    usize m_rx_ring_count = 0u;
    usize m_tx_ring_count = 0u;
    usize m_tx_bufs_off = 0u;
    u32 m_rx_cur = 0u;
    u32 m_tx_tail = 0u;
    bool m_rx_discard_until_eop = false;
    bool m_all_multi = true;
    bool m_initialized = false;
    DmaBuffer m_dma{};
    Atomic<u64> m_rx_packets{0u};
    Atomic<u64> m_tx_packets{0u};
    Atomic<u64> m_rx_bytes{0u};
    Atomic<u64> m_tx_bytes{0u};
    Atomic<u64> m_rx_fifo_overruns{0u};
    Atomic<u64> m_rx_crc_errors{0u};
#else
    MacAddr m_mac{};
    u32 m_mtu = kDefaultEthernetMtu;
#endif
};

} // namespace cmdeck
