#pragma once
#include "cmdeck/abi/prelude.h"

#include "keel/atomic.h"
#include "cmdeck/kernel/dma.h"
#include "cmdeck/kernel/gpu_hal.h"
#include "cmdeck/kernel/net_device.h"
#include "cmdeck/kernel/page_alloc.h"
#include "cmdeck/kernel/pcie.h"
#include "cmdeck/kernel/spinlock.h"
#include "cmdeck/drivers/usb.h"
#include "cmdeck/drivers/xhci.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/ref.h"
#include "keel/smart_ptr.h"
#include "keel/static_array.h"
#include "keel/string.h"
#include "keel/sync.h"

namespace cmdeck {

// ============================================================================
// Portable NIC ID & Capability matchers
// ============================================================================
[[nodiscard]] bool is_intel_e1000e_pci_id(u16 vendor_id, u16 device_id) noexcept;
[[nodiscard]] u32 intel_e1000e_max_mtu_for_device(u16 device_id) noexcept;
[[nodiscard]] bool is_intel_e1000e_pch_device(u16 device_id) noexcept;

[[nodiscard]] bool is_intel_igc_pci_id(u16 vendor_id, u16 device_id) noexcept;
[[nodiscard]] bool is_realtek_r8169_pci_id(u16 vendor_id, u16 device_id) noexcept;
[[nodiscard]] u32 realtek_r8169_max_mtu_for_device(u16 device_id) noexcept;
[[nodiscard]] bool is_usb_rtl8153_id(u16 vendor_id, u16 product_id) noexcept;

// ============================================================================
// Intel PCH LAN e1000e (82574L / I217 / I218 / I219)
//   - Deep DMA rings: up to 1024 RX / 256 TX x 16 KiB single-descriptor Jumbo slots
//   - Jumbo Frames up to MTU 9000 (hardware-capped to 1500 on I218-V)
//   - PCH Jumbo RXCSUM silicon errata guard, IEEE 802.3az EEE disable, 802.3x PAUSE,
//     ITR=0 zero interrupt moderation, and MSI/MSI-X NAPI hybrid wakeup
// ============================================================================
class IntelE1000eDevice final : public NetDevice {
public:
    static constexpr usize kMaxRxDescCount = 1024u;
    static constexpr usize kMaxTxDescCount = 256u;
    static constexpr usize kRxDescCount = kMaxRxDescCount;
    static constexpr usize kTxDescCount = kMaxTxDescCount;
    static constexpr usize kSlotBytes = 16384u; // 16 KiB (RCTL.BSEX=1, BSIZE=01b)

    IntelE1000eDevice() noexcept = default;
    ~IntelE1000eDevice() noexcept override { shutdown(); }

    IntelE1000eDevice(const IntelE1000eDevice&) = delete;
    IntelE1000eDevice& operator=(const IntelE1000eDevice&) = delete;

    [[nodiscard]] Error init_mmio(PageBitmapAllocator& pages, GpuMmioIo& mmio, u16 device_id) noexcept;
#if defined(KEEL_FREESTANDING)
    [[nodiscard]] Error init_pci(PageBitmapAllocator& pages, PcieBus& bus, const PcieDeviceInfo& dev) noexcept;
#endif
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
    [[nodiscard]] usize rx_ring_size() const noexcept { return m_rx_ring_count; }
    [[nodiscard]] usize tx_ring_size() const noexcept { return m_tx_ring_count; }
    [[nodiscard]] MacAddr mac_addr() const noexcept override { return m_mac; }
    [[nodiscard]] u32 mtu() const noexcept override { return m_mtu; }
    [[nodiscard]] u32 max_mtu() const noexcept override { return m_max_mtu; }
    [[nodiscard]] Error set_mtu(u32 new_mtu) noexcept override;
    [[nodiscard]] Error set_all_multicast(bool enabled) noexcept override;
    [[nodiscard]] bool is_link_up() const noexcept override;
    [[nodiscard]] StringRef driver_name() const noexcept override { return "intel-e1000e"; }
    [[nodiscard]] NetDeviceStats stats() const noexcept override;
    void append_diag(FixedString<64>& out) const noexcept override;

    [[nodiscard]] bool has_rx_irq() const noexcept override {
        return m_irq_enabled.load(MemoryOrder::Acquire);
    }
    void set_irq_enabled_for_test(bool enabled) noexcept {
        m_irq_enabled.store(enabled, MemoryOrder::Release);
    }
    void set_rx_wake_callback(NetRxWakeFn fn, void* ctx) noexcept override;
    void arm_rx_irq() noexcept override;
    void handle_rx_irq() noexcept;

    [[nodiscard]] Error send_frame(ByteRef frame) noexcept override;
    [[nodiscard]] usize poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept override;
    [[nodiscard]] usize poll_rx_meta(FunctionRef<void(const NetRxFrame&)> on_frame,
                                     usize budget) noexcept override;

private:
    static void msi_isr_thunk(u32 irq_num, void* ctx) noexcept;
    bool acquire_swflag() noexcept;
    void release_swflag() noexcept;
    void disable_eee_and_setup_flow_ctrl() noexcept;
    void apply_rx_config_locked() noexcept;

    Mutex m_tx_mu{};
    Mutex m_rx_mu{};
    IrqSpinLock m_irq_cb_lock{};
    GpuMmioIo* m_mmio = nullptr;
    LiveMmioIo m_live_mmio{};
    u8* m_mapped = nullptr;
    usize m_mapped_bytes = 0u;
    PcieBus* m_irq_pci = nullptr;
    PcieMsiHandle m_msi_handle{};
    DmaBuffer m_dma{};
    MacAddr m_mac{};
    u16 m_device_id = 0u;
    u32 m_mtu = kDefaultEthernetMtu;
    u32 m_max_mtu = kJumboEthernetMtu;
    usize m_rx_ring_count = 0u;
    usize m_tx_ring_count = 0u;
    usize m_tx_bufs_off = 0u;
    u32 m_rx_cur = 0u;
    u32 m_tx_tail = 0u;
    bool m_is_pch = false;
    bool m_all_multi = true;
    bool m_hw_rx_csum = true;
    bool m_initialized = false;
    Atomic<bool> m_irq_enabled{false};
    NetRxWakeFn m_wake_fn = nullptr;
    void* m_wake_ctx = nullptr;
    Atomic<u64> m_rx_packets{0u};
    Atomic<u64> m_tx_packets{0u};
    Atomic<u64> m_rx_bytes{0u};
    Atomic<u64> m_tx_bytes{0u};
    Atomic<u64> m_rx_fifo_overruns{0u};
    Atomic<u64> m_rx_crc_errors{0u};
    Atomic<u64> m_irq_count{0u};
};

// ============================================================================
// Intel I225 / I226 2.5GbE (igc) & 82576 (igb)
//   - Deep DMA rings: up to 1024 RX / 256 TX x 12 KiB single-descriptor Jumbo slots
//   - Jumbo Frames up to MTU 9216 (RCTL.LPE + RLPML + SRRCTL0=12)
//   - IEEE 802.3az EEE disable (EEER + IPCNFG), 802.3x PAUSE, EITR0=0, MSI-X/MSI NAPI
// ============================================================================
class IntelIgcDevice final : public NetDevice {
public:
    static constexpr usize kMaxRxDescCount = 1024u;
    static constexpr usize kMaxTxDescCount = 256u;
    static constexpr usize kRxDescCount = kMaxRxDescCount;
    static constexpr usize kTxDescCount = kMaxTxDescCount;
    static constexpr usize kSlotBytes = 12288u; // 12 KiB (SRRCTL0 BSIZEPACKET = 12)

    IntelIgcDevice() noexcept = default;
    ~IntelIgcDevice() noexcept override { shutdown(); }

    IntelIgcDevice(const IntelIgcDevice&) = delete;
    IntelIgcDevice& operator=(const IntelIgcDevice&) = delete;

    [[nodiscard]] Error init_mmio(PageBitmapAllocator& pages, GpuMmioIo& mmio, u16 device_id) noexcept;
#if defined(KEEL_FREESTANDING)
    [[nodiscard]] Error init_pci(PageBitmapAllocator& pages, PcieBus& bus, const PcieDeviceInfo& dev) noexcept;
#endif
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
    [[nodiscard]] usize rx_ring_size() const noexcept { return m_rx_ring_count; }
    [[nodiscard]] usize tx_ring_size() const noexcept { return m_tx_ring_count; }
    [[nodiscard]] MacAddr mac_addr() const noexcept override { return m_mac; }
    [[nodiscard]] u32 mtu() const noexcept override { return m_mtu; }
    [[nodiscard]] u32 max_mtu() const noexcept override { return kMaxJumboEthernetMtu; }
    [[nodiscard]] Error set_mtu(u32 new_mtu) noexcept override;
    [[nodiscard]] Error set_all_multicast(bool enabled) noexcept override;
    [[nodiscard]] bool is_link_up() const noexcept override;
    [[nodiscard]] StringRef driver_name() const noexcept override { return "intel-igc"; }
    [[nodiscard]] NetDeviceStats stats() const noexcept override;
    void append_diag(FixedString<64>& out) const noexcept override;

    [[nodiscard]] bool has_rx_irq() const noexcept override {
        return m_irq_enabled.load(MemoryOrder::Acquire);
    }
    void set_irq_enabled_for_test(bool enabled) noexcept {
        m_irq_enabled.store(enabled, MemoryOrder::Release);
    }
    void set_rx_wake_callback(NetRxWakeFn fn, void* ctx) noexcept override;
    void arm_rx_irq() noexcept override;
    void handle_rx_irq() noexcept;

    [[nodiscard]] Error send_frame(ByteRef frame) noexcept override;
    [[nodiscard]] usize poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept override;
    [[nodiscard]] usize poll_rx_meta(FunctionRef<void(const NetRxFrame&)> on_frame,
                                     usize budget) noexcept override;

private:
    static void msi_isr_thunk(u32 irq_num, void* ctx) noexcept;
    void apply_rx_config_locked() noexcept;

    Mutex m_tx_mu{};
    Mutex m_rx_mu{};
    IrqSpinLock m_irq_cb_lock{};
    GpuMmioIo* m_mmio = nullptr;
    LiveMmioIo m_live_mmio{};
    u8* m_mapped = nullptr;
    usize m_mapped_bytes = 0u;
    PcieBus* m_irq_pci = nullptr;
    PcieMsiHandle m_msi_handle{};
    DmaBuffer m_dma{};
    MacAddr m_mac{};
    u16 m_device_id = 0u;
    u32 m_mtu = kDefaultEthernetMtu;
    usize m_rx_ring_count = 0u;
    usize m_tx_ring_count = 0u;
    usize m_tx_bufs_off = 0u;
    u32 m_rx_cur = 0u;
    u32 m_tx_tail = 0u;
    bool m_all_multi = true;
    bool m_initialized = false;
    Atomic<bool> m_irq_enabled{false};
    NetRxWakeFn m_wake_fn = nullptr;
    void* m_wake_ctx = nullptr;
    Atomic<u64> m_rx_packets{0u};
    Atomic<u64> m_tx_packets{0u};
    Atomic<u64> m_rx_bytes{0u};
    Atomic<u64> m_tx_bytes{0u};
    Atomic<u64> m_rx_fifo_overruns{0u};
    Atomic<u64> m_rx_crc_errors{0u};
    Atomic<u64> m_irq_count{0u};
};

// ============================================================================
// Realtek RTL8111/8168 (1GbE), RTL810x, Killer E2600/E3000, RTL8125/8126 (2.5/5GbE)
//   - Deep DMA rings: up to 1024 RX / 256 TX x 12 KiB (0x3000, fits 14-bit 0x3FFF mask!)
//   - Jumbo Frames up to MTU 9000 (hardware-capped to 1500 on RTL810x Fast Ethernet)
//   - IEEE 802.3az EEE disable (MDIO MMD 7.60 / 7.62), 802.3x PAUSE, IntrMitigate=0, MSI-X NAPI
// ============================================================================
class RealtekR8169Device final : public NetDevice {
public:
    static constexpr usize kMaxRxDescCount = 1024u;
    static constexpr usize kMaxTxDescCount = 256u;
    static constexpr usize kRxDescCount = kMaxRxDescCount;
    static constexpr usize kTxDescCount = kMaxTxDescCount;
    static constexpr usize kSlotBytes = 12288u; // 12 KiB (strictly <= 0x3FFF R8169Desc length field!)

    RealtekR8169Device() noexcept = default;
    ~RealtekR8169Device() noexcept override { shutdown(); }

    RealtekR8169Device(const RealtekR8169Device&) = delete;
    RealtekR8169Device& operator=(const RealtekR8169Device&) = delete;

    [[nodiscard]] Error init_mmio(PageBitmapAllocator& pages, GpuMmioIo& mmio, u16 device_id) noexcept;
#if defined(KEEL_FREESTANDING)
    [[nodiscard]] Error init_pci(PageBitmapAllocator& pages, PcieBus& bus, const PcieDeviceInfo& dev) noexcept;
#endif
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
    [[nodiscard]] bool is_8125_family() const noexcept { return m_is_8125; }
    [[nodiscard]] usize rx_ring_size() const noexcept { return m_rx_ring_count; }
    [[nodiscard]] usize tx_ring_size() const noexcept { return m_tx_ring_count; }
    [[nodiscard]] MacAddr mac_addr() const noexcept override { return m_mac; }
    [[nodiscard]] u32 mtu() const noexcept override { return m_mtu; }
    [[nodiscard]] u32 max_mtu() const noexcept override { return m_max_mtu; }
    [[nodiscard]] Error set_mtu(u32 new_mtu) noexcept override;
    [[nodiscard]] Error set_all_multicast(bool enabled) noexcept override;
    [[nodiscard]] bool is_link_up() const noexcept override;
    [[nodiscard]] StringRef driver_name() const noexcept override {
        return m_is_8125 ? "realtek-r8125" : "realtek-r8168";
    }
    [[nodiscard]] NetDeviceStats stats() const noexcept override;
    void append_diag(FixedString<64>& out) const noexcept override;

    [[nodiscard]] bool has_rx_irq() const noexcept override {
        return m_irq_enabled.load(MemoryOrder::Acquire);
    }
    void set_irq_enabled_for_test(bool enabled) noexcept {
        m_irq_enabled.store(enabled, MemoryOrder::Release);
    }
    void set_rx_wake_callback(NetRxWakeFn fn, void* ctx) noexcept override;
    void arm_rx_irq() noexcept override;
    void handle_rx_irq() noexcept;

    [[nodiscard]] Error send_frame(ByteRef frame) noexcept override;
    [[nodiscard]] usize poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept override;
    [[nodiscard]] usize poll_rx_meta(FunctionRef<void(const NetRxFrame&)> on_frame,
                                     usize budget) noexcept override;

private:
    static void msi_isr_thunk(u32 irq_num, void* ctx) noexcept;
    void disable_eee_and_enable_pause() noexcept;
    void apply_mtu_registers_locked() noexcept;

    Mutex m_tx_mu{};
    Mutex m_rx_mu{};
    IrqSpinLock m_irq_cb_lock{};
    GpuMmioIo* m_mmio = nullptr;
    LiveMmioIo m_live_mmio{};
    u8* m_mapped = nullptr;
    usize m_mapped_bytes = 0u;
    PcieBus* m_irq_pci = nullptr;
    PcieMsiHandle m_msi_handle{};
    DmaBuffer m_dma{};
    MacAddr m_mac{};
    u16 m_device_id = 0u;
    u32 m_mtu = kDefaultEthernetMtu;
    u32 m_max_mtu = kJumboEthernetMtu;
    usize m_rx_ring_count = 0u;
    usize m_tx_ring_count = 0u;
    usize m_tx_bufs_off = 0u;
    u32 m_rx_cur = 0u;
    u32 m_tx_tail = 0u;
    Atomic<u64> m_rx_packets{0u};
    Atomic<u64> m_tx_packets{0u};
    Atomic<u64> m_rx_bytes{0u};
    Atomic<u64> m_tx_bytes{0u};
    Atomic<u64> m_rx_fifo_overruns{0u};
    Atomic<u64> m_rx_desc_overruns{0u};
    Atomic<u64> m_rx_crc_errors{0u};
    Atomic<u64> m_irq_count{0u};
    Atomic<u32> m_err_isr{0u};
    u32 m_resync_ticks = 0u;
    bool m_is_8125 = false;
    bool m_all_multi = true;
    bool m_initialized = false;
    Atomic<bool> m_irq_enabled{false};
    NetRxWakeFn m_wake_fn = nullptr;
    void* m_wake_ctx = nullptr;
};

// ============================================================================
// Portable USB CDC-NCM NTB16 & Realtek RTL8153 framing codecs
// ============================================================================
[[nodiscard]] usize ncm_pack_ntb16(ByteRef eth_frame, u16 seq, MutByteRef out_ntb) noexcept;
[[nodiscard]] usize ncm_unpack_ntb16(ByteRef ntb, FunctionRef<void(ByteRef)> on_frame) noexcept;

[[nodiscard]] usize rtl8153_pack_tx(ByteRef eth_frame, MutByteRef out_pkt) noexcept;
[[nodiscard]] usize rtl8153_unpack_rx(ByteRef pkt, FunctionRef<void(ByteRef)> on_frame) noexcept;

#if defined(KEEL_FREESTANDING)

// USB CDC-NCM (class 0x02/0x0D) — smartphone USB tethering & USB-C Ethernet docks.
class UsbCdcNcmDevice final : public NetDevice {
public:
    static constexpr usize kRxSlots = 4u;
    static constexpr usize kSlotStride = 16384u; // 16 KiB avoids xHCI Babble on aggregated NTB16 bursts

    UsbCdcNcmDevice() noexcept = default;
    ~UsbCdcNcmDevice() noexcept override { shutdown(); }

    UsbCdcNcmDevice(const UsbCdcNcmDevice&) = delete;
    UsbCdcNcmDevice& operator=(const UsbCdcNcmDevice&) = delete;

    [[nodiscard]] Error init(PageBitmapAllocator& pages, UsbBus& bus, const UsbDeviceRecord& dev) noexcept;
    void shutdown() noexcept;

    [[nodiscard]] MacAddr mac_addr() const noexcept override { return m_mac; }
    [[nodiscard]] u32 mtu() const noexcept override { return 1500u; }
    [[nodiscard]] StringRef driver_name() const noexcept override { return "usb-cdc-ncm"; }
    [[nodiscard]] Error send_frame(ByteRef frame) noexcept override;
    [[nodiscard]] usize poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept override;

private:
    UsbBus* m_bus = nullptr;
    XhciController* m_xhci = nullptr;
    u8 m_slot_id = 0u;
    u8 m_ep_in = 0u;
    u8 m_ep_out = 0u;
    u16 m_seq = 0u;
    MacAddr m_mac{};
    bool m_initialized = false;
    DmaBuffer m_rx_dma{};
    StaticArray<u64, kRxSlots> m_rx_trb{};
    StaticArray<bool, kRxSlots> m_rx_inflight{};
    IrqSpinLock m_tx_lock{};
};

// USB Realtek RTL8152/RTL8153/RTL8156 Ethernet dongle driver.
class UsbRtl8153Device final : public NetDevice {
public:
    static constexpr usize kRxSlots = 4u;
    static constexpr usize kSlotStride = 4096u;

    UsbRtl8153Device() noexcept = default;
    ~UsbRtl8153Device() noexcept override { shutdown(); }

    UsbRtl8153Device(const UsbRtl8153Device&) = delete;
    UsbRtl8153Device& operator=(const UsbRtl8153Device&) = delete;

    [[nodiscard]] Error init(PageBitmapAllocator& pages, UsbBus& bus, const UsbDeviceRecord& dev) noexcept;
    void shutdown() noexcept;

    [[nodiscard]] MacAddr mac_addr() const noexcept override { return m_mac; }
    [[nodiscard]] u32 mtu() const noexcept override { return 1500u; }
    [[nodiscard]] StringRef driver_name() const noexcept override { return "usb-rtl8153"; }
    [[nodiscard]] Error send_frame(ByteRef frame) noexcept override;
    [[nodiscard]] usize poll_rx(FunctionRef<void(ByteRef)> on_frame) noexcept override;

private:
    UsbBus* m_bus = nullptr;
    XhciController* m_xhci = nullptr;
    u8 m_slot_id = 0u;
    u8 m_ep_in = 0u;
    u8 m_ep_out = 0u;
    MacAddr m_mac{};
    bool m_initialized = false;
    DmaBuffer m_rx_dma{};
    StaticArray<u64, kRxSlots> m_rx_trb{};
    StaticArray<bool, kRxSlots> m_rx_inflight{};
    IrqSpinLock m_tx_lock{};
};

// Probes PCI and USB NICs, preferring any interface with an active physical link (`is_link_up()`).
[[nodiscard]] UniquePtr<NetDevice> probe_best_nic(PageBitmapAllocator& pages,
                                                  PcieBus* pci,
                                                  ArrayRef<UsbBus*> usb_buses,
                                                  const FdtSummary* fdt = nullptr) noexcept;

#endif // KEEL_FREESTANDING

} // namespace cmdeck
