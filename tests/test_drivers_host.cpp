#include "cmdeck/drivers/hda_codec.h"
#include "cmdeck/drivers/nic_drivers.h"
#include "cmdeck/drivers/nvidia_compute.h"
#include "cmdeck/drivers/nvidia_display.h"
#include "cmdeck/drivers/ps2_kbd.h"
#include "cmdeck/drivers/usb.h"
#include "cmdeck/drivers/usb_audio.h"
#include "cmdeck/drivers/usb_msc.h"
#include "keel/array.h"
#include "keel/core.h"
#include "keel/format.h"
#include "keel/memory.h"
#include "keel/static_array.h"

namespace {

using namespace cmdeck;

struct TestState {
    u32 passed = 0u;
    u32 failed = 0u;
    void check(bool cond, const char* name) noexcept {
        if (cond) ++passed;
        else { ++failed; keel::println("[FAIL] {}", name); }
    }
};

class FakeNicMmio final : public GpuMmioIo {
public:
    explicit FakeNicMmio(usize bytes = 0x10000u) noexcept {
        m_regs.resize(bytes, u8{0});
    }

    void clear(usize bytes = 0x10000u) noexcept {
        m_regs.clear();
        m_regs.resize(bytes, u8{0});
    }

    [[nodiscard]] u32 read32(usize offset) const noexcept override {
        if (offset + 4u > m_regs.size()) return 0u;
        u32 v = 0u;
        mem_copy(&v, m_regs.data() + offset, sizeof(v));
        return v;
    }

    void write32(usize offset, u32 value) noexcept override {
        if (offset + 4u > m_regs.size()) return;
        // Simulate Intel CTRL.RST (bit 26): self-clears and wipes volatile RAL0/RAH0 if UEFI-seeded
        if (offset == 0x0000u && (value & (1u << 26)) != 0u) {
            ++ctrl_resets;
            value &= ~(1u << 26);
            if (wipe_mac_on_ctrl_rst && m_regs.size() >= 0x5408u) {
                mem_zero(m_regs.data() + 0x5400u, 8u);
            }
        }
        if (offset == 0xC018u || offset == 0x2818u) {
            ++rdt_writes;
        }
        if (offset == 0x1528u || offset == 0x00D8u) {
            ++irq_mask_clear_writes;
        }
        // Auto-complete Intel MDIC (0x0020) READY bit (1<<28) and Realtek PHYAR (0x60) MDIO flag
        if (mdio_intel_mode && offset == 0x0020u) {
            const u32 op = (value >> 26) & 0x03u;
            if (op == 1u) { // Write
                last_mdio_write = as<u16>(value & 0xFFFFu);
                ++mdio_writes;
                value |= (1u << 28);
            } else if (op == 2u) { // Read
                value = (value & 0xFFFF0000u) | as<u32>(mdio_read_value) | (1u << 28);
            }
        } else if (mdio_realtek_mode && offset == 0x0060u) {
            if ((value & 0x80000000u) != 0u) {
                // Write: hardware clears bit 31 on completion
                last_mdio_write = as<u16>(value & 0xFFFFu);
                ++mdio_writes;
                value &= ~0x80000000u;
            } else {
                // Read: hardware sets bit 31 on completion
                value = 0x80000000u | (value & 0x001F0000u) | as<u32>(mdio_read_value);
            }
        }
        mem_copy(m_regs.data() + offset, &value, sizeof(value));
    }

    [[nodiscard]] u16 read16(usize offset) const noexcept override {
        if (offset + 2u > m_regs.size()) return 0u;
        u16 v = 0u;
        mem_copy(&v, m_regs.data() + offset, sizeof(v));
        return v;
    }

    void write16(usize offset, u16 value) noexcept override {
        if (offset + 2u > m_regs.size()) return;
        mem_copy(m_regs.data() + offset, &value, sizeof(value));
    }

    [[nodiscard]] u8 read8(usize offset) const noexcept override {
        if (offset >= m_regs.size()) return 0u;
        return m_regs[offset];
    }

    void write8(usize offset, u8 value) noexcept override {
        if (offset >= m_regs.size()) return;
        // Realtek CR.RST (0x37 bit 4) auto-clears on reset completion
        if (offset == 0x37u && (value & 0x10u) != 0u) {
            value = as<u8>(value & ~u8{0x10u});
        }
        m_regs[offset] = value;
    }

    void udelay(u32 /*usec*/) const noexcept override {}
    [[nodiscard]] usize window_size() const noexcept override { return m_regs.size(); }

    bool mdio_intel_mode = false;
    bool mdio_realtek_mode = false;
    bool wipe_mac_on_ctrl_rst = false;
    u16 mdio_read_value = 0x0006u; // Simulate advertised 100M/1G EEE bits initially active!
    u16 last_mdio_write = 0xFFFFu;
    u32 mdio_writes = 0u;
    u32 ctrl_resets = 0u;
    u32 rdt_writes = 0u;
    u32 irq_mask_clear_writes = 0u;

private:
    Array<u8> m_regs{};
};

struct HostDmaPool {
    static constexpr usize kPages = 6400u; // 25 MiB (enough for full 1024 RX / 256 TX x 16 KiB tier!)
    Array<u8> backing{};
    Array<u64> bitmap{};
    PageBitmapAllocator alloc{};

    bool init() noexcept {
        backing.resize((kPages + 2u) * PageBitmapAllocator::kPageSize, u8{0});
        bitmap.resize(PageBitmapAllocator::required_bitmap_words(kPages), u64{0});
        const usize raw = reinterpret_cast<usize>(backing.data());
        const usize aligned = (raw + PageBitmapAllocator::kPageSize - 1u) &
                              ~(PageBitmapAllocator::kPageSize - 1u);
        return alloc.init(as<u64>(aligned), kPages, bitmap.as_mut_ref()).is_ok();
    }
};

struct SimIntelRxDesc {
    u64 addr;
    u16 length;
    u16 checksum;
    u8 status;
    u8 errors;
    u16 special;
};

struct SimIntelTxDesc {
    u64 addr;
    u16 length;
    u8 cso;
    u8 cmd;
    u8 status;
    u8 css;
    u16 special;
};

struct SimRtlDesc {
    u32 opts1;
    u32 opts2;
    u64 addr;
};

} // namespace

keel::i32 main() {
    TestState st{};

    // 1. USB-MSC BOT §5.1: zero-data commands MUST clear bmCBWFlags bit 7 (0x00).
    {
        const u8 tur_cdb[6] = {0x00u, 0u, 0u, 0u, 0u, 0u};
        u8 cbw[31]{};
        st.check(encode_msc_cbw(42u, 0u, true, 0u, ByteRef(tur_cdb, 6u), MutByteRef(cbw, 31u)).is_ok(), "msc.cbw_zero_ok");
        st.check(cbw[12] == 0x00u, "msc.cbw_zero_flags_cleared");

        const u8 inq_cdb[6] = {0x12u, 0u, 0u, 0u, 36u, 0u};
        st.check(encode_msc_cbw(43u, 36u, true, 0u, ByteRef(inq_cdb, 6u), MutByteRef(cbw, 31u)).is_ok(), "msc.cbw_in_ok");
        st.check(cbw[12] == 0x80u, "msc.cbw_in_flag_set");
    }

    // 2. Early 13-byte USBS CSW detection on Data-IN short packet.
    {
        u8 csw_bytes[13]{};
        csw_bytes[0] = 'U'; csw_bytes[1] = 'S'; csw_bytes[2] = 'B'; csw_bytes[3] = 'S';
        csw_bytes[4] = 99u;
        csw_bytes[12] = 1u;
        MscCsw out{};
        st.check(try_decode_early_msc_csw(ByteRef(csw_bytes, 13u), 99u, out), "msc.early_csw_detected");
        st.check(out.tag == 99u && out.status == 1u, "msc.early_csw_fields");
        st.check(!try_decode_early_msc_csw(ByteRef(csw_bytes, 13u), 100u, out), "msc.early_csw_wrong_tag");
    }

    // 3. SuperSpeed USB descriptor parser with Companion descriptor (0x30).
    {
        const u8 cfg[] = {
            9u, 0x02u, 38u, 0u, 1u, 1u, 0u, 0x80u, 50u,
            9u, 0x04u, 0u, 0u, 2u, 0x08u, 0x06u, 0x50u, 0u,
            7u, 0x05u, 0x81u, 0x02u, 0x00u, 0x04u, 0u,
            6u, 0x30u, 0x07u, 0x00u, 0x00u, 0x00u,
            7u, 0x05u, 0x02u, 0x02u, 0x00u, 0x04u, 0u,
        };
        auto parsed = parse_usb_configuration(ByteRef(cfg, sizeof(cfg)));
        st.check(parsed.is_ok(), "usb.ss_cfg_parse");
        if (parsed.is_ok()) {
            const auto* alt = parsed.value().find_class_alt(0x08u, u8{0x06u}, u8{0x50u});
            st.check(alt != nullptr, "usb.ss_msc_alt_found");
            if (alt) {
                const auto* ep_in = alt->find_endpoint(UsbEndpointType::Bulk, true);
                st.check(ep_in && ep_in->max_packet_size == 1024u && ep_in->max_burst == 7u, "usb.ss_ep_burst");
            }
        }
    }

    // 4. PS/2 Set 1 decoder.
    {
        Ps2ScancodeDecoder dec{};
        Ps2KeyEvent ev{};
        st.check(dec.feed_byte(0x1Eu, ev) && ev.pressed && ev.ascii == 'a', "ps2.decode_a");
    }

    // 5. Chip-specific MTU limits across e1000e, igc, and r8169 families.
    {
        st.check(is_realtek_r8169_pci_id(0x10ECu, 0x8168u), "nic.rtl8168_classified");
        st.check(realtek_r8169_max_mtu_for_device(0x8136u) == 1500u, "nic.rtl810x_mtu_1500");
        st.check(realtek_r8169_max_mtu_for_device(0x8168u) == 9000u, "nic.rtl8168_mtu_9000");
        st.check(realtek_r8169_max_mtu_for_device(0x8125u) == 9000u, "nic.rtl8125_mtu_9000");
        st.check(intel_e1000e_max_mtu_for_device(0x1559u) == 1500u, "nic.i218v_mtu_1500");
        st.check(intel_e1000e_max_mtu_for_device(0x156Fu) == 9000u, "nic.i219lm_mtu_9000");
        st.check(intel_e1000e_max_mtu_for_device(0x10D3u) == 9000u, "nic.82574l_mtu_9000");
    }

    HostDmaPool pool{};
    st.check(pool.init(), "nic.dma_pool_init");

    // 6. IntelIgcDevice (I226-LM 2.5GbE): CTRL.RST MAC preservation, 1024-desc ring, EEE off, EITR0=0,
    //    802.3x PAUSE, Jumbo 9000, batched RDT doorbell & race-free NAPI arm_rx_irq().
    {
        FakeNicMmio mmio(0x10000u);
        mmio.wipe_mac_on_ctrl_rst = true;
        // Pre-seed UEFI MAC 00:1B:21:AA:BB:CC in RAL0/RAH0 (with AV bit 31) to verify preservation across CTRL.RST
        mmio.write32(0x5400u, 0xAA211B00u);
        mmio.write32(0x5404u, 0x8000CCBBu);
        // Pre-seed EEER LPI bits (16,17) and IPCNFG EEE bits (2,3,4) to verify driver clears them!
        mmio.write32(0x0E30u, (1u << 16) | (1u << 17) | 0x01u);
        mmio.write32(0x0E38u, (1u << 2) | (1u << 3) | (1u << 4) | 0x01u);
        mmio.write32(0x1680u, 0x00000100u); // Non-zero EITR0 before init

        IntelIgcDevice igc{};
        st.check(igc.init_mmio(pool.alloc, mmio, 0x125Bu).is_ok(), "igc.init_ok");
        st.check(mmio.ctrl_resets >= 1u, "igc.ctrl_rst_issued");
        const MacAddr expected_mac{0x00u, 0x1Bu, 0x21u, 0xAAu, 0xBBu, 0xCCu};
        st.check(igc.mac_addr() == expected_mac && (mmio.read32(0x5404u) & 0x80000000u) != 0u,
                 "igc.uefi_mac_preserved_across_rst");
        st.check(igc.rx_ring_size() == 1024u && igc.tx_ring_size() == 256u, "igc.ring_1024_256");
        st.check((mmio.read32(0x0E30u) & ((1u << 16) | (1u << 17))) == 0u, "igc.eee_lpi_disabled");
        st.check((mmio.read32(0x0E38u) & ((1u << 2) | (1u << 3) | (1u << 4))) == 0u, "igc.eee_adv_disabled");
        st.check(mmio.read32(0x1680u) == 0u, "igc.eitr0_zero_coalescing");
        st.check(mmio.read32(0xC00Cu) == 12u, "igc.srrctl_12k_slot");
        st.check((mmio.read32(0x0000u) & ((1u << 27) | (1u << 28))) == ((1u << 27) | (1u << 28)), "igc.pause_enabled");

        // Reject Jumbo frame while MTU is still default 1500.
        Array<u8> jumbo_tx;
        jumbo_tx.resize(9014u, u8{0x5Au});
        st.check(igc.send_frame(jumbo_tx.as_ref()).is_err(), "igc.reject_jumbo_at_1500");

        // Switch dynamically to MTU 9000 -> verify RLPML=9022 and RCTL.LPE (1<<5).
        st.check(igc.set_mtu(9000u).is_ok(), "igc.set_mtu_9000");
        st.check(igc.mtu() == 9000u, "igc.mtu_is_9000");
        st.check(mmio.read32(0x5004u) == 9022u, "igc.rlpml_9022");
        st.check((mmio.read32(0x0100u) & (1u << 5)) != 0u, "igc.rctl_lpe_set");
        st.check(igc.send_frame(jumbo_tx.as_ref()).is_ok(), "igc.send_jumbo_9014_ok");

        // Simulate 200 incoming 9014-byte Jumbo frames in RX DMA ring and test NAPI budget = 64.
        const u64 rdb = as<u64>(mmio.read32(0xC000u)) | (as<u64>(mmio.read32(0xC004u)) << 32);
        auto* rx_ring = reinterpret_cast<SimIntelRxDesc*>(as<usize>(rdb));
        for (usize i = 0u; i < 200u; ++i) {
            u8* buf = reinterpret_cast<u8*>(as<usize>(rx_ring[i].addr));
            buf[0] = as<u8>(i & 0xFFu);
            buf[9013] = as<u8>((i * 7u) & 0xFFu);
            rx_ring[i].length = 9014u;
            rx_ring[i].errors = 0u;
            rx_ring[i].status = 0x63u; // DD | EOP | TCPCS | IPCS
        }

        usize seen_total = 0u;
        bool csum_all_ok = true;
        bool payload_ok = true;
        auto cb = [&](const NetRxFrame& rf) {
            if (rf.bytes.size() != 9014u) payload_ok = false;
            else if (rf.bytes[0] != as<u8>(seen_total & 0xFFu) ||
                     rf.bytes[9013] != as<u8>((seen_total * 7u) & 0xFFu)) {
                payload_ok = false;
            }
            if (!rf.l3_csum_verified || !rf.l4_csum_verified) csum_all_ok = false;
            ++seen_total;
        };
        mmio.rdt_writes = 0u;
        st.check(igc.poll_rx_meta(cb, 64u) == 64u, "igc.napi_budget_batch1_64");
        st.check(mmio.rdt_writes == 1u && mmio.read32(0xC018u) == 63u, "igc.batched_single_rdt_write");
        st.check(igc.poll_rx_meta(cb, 64u) == 64u, "igc.napi_budget_batch2_64");
        st.check(igc.poll_rx_meta(cb, 100u) == 72u, "igc.napi_budget_batch3_72");
        st.check(seen_total == 200u && payload_ok && csum_all_ok, "igc.zero_drop_jumbo_rx_integrity");

        // Verify race-free Linux-NAPI arm_rx_irq(): if a frame lands right as IRQs are unmasked,
        // arm_rx_irq() must detect DD on post-unmask re-check, re-mask EIMC, and invoke wake callback!
        u32 woke_count = 0u;
        const auto wake_thunk = [](void* ctx) noexcept {
            ++(*static_cast<u32*>(ctx));
        };
        igc.set_rx_wake_callback(wake_thunk, &woke_count);
        igc.set_irq_enabled_for_test(true);
        rx_ring[200].length = 64u;
        rx_ring[200].errors = 0u;
        rx_ring[200].status = 0x03u; // DD | EOP at current m_rx_cur (200)
        const u32 mask_clears_before = mmio.irq_mask_clear_writes;
        igc.arm_rx_irq();
        st.check(woke_count == 1u && mmio.irq_mask_clear_writes > mask_clears_before,
                 "igc.arm_rx_irq_catches_race_and_remasks");
        igc.shutdown();
    }

    // 7. IntelE1000eDevice: I218-V MTU cap vs I219-LM MTU 9000 + PCH Jumbo RXCSUM errata guard + MDIO EEE disable.
    {
        FakeNicMmio mmio(0x8000u);
        mmio.mdio_intel_mode = true;
        mmio.write32(0x0F00u, 1u << 5); // EXTCNF_CTRL SWFLAG

        IntelE1000eDevice i218v{};
        st.check(i218v.init_mmio(pool.alloc, mmio, 0x1559u).is_ok(), "e1000e.i218v_init");
        st.check(i218v.max_mtu() == 1500u && i218v.set_mtu(9000u).is_err(), "e1000e.i218v_rejects_jumbo");
        i218v.shutdown();

        mmio.clear(0x8000u);
        mmio.mdio_intel_mode = true;
        mmio.mdio_writes = 0u;
        mmio.write32(0x0E30u, (1u << 16) | (1u << 17));
        mmio.write32(0x0E38u, (1u << 2) | (1u << 3));

        IntelE1000eDevice i219{};
        st.check(i219.init_mmio(pool.alloc, mmio, 0x156Fu).is_ok(), "e1000e.i219_init");
        st.check(i219.rx_ring_size() == 1024u && i219.tx_ring_size() == 256u, "e1000e.ring_1024_256");
        st.check(mmio.mdio_writes >= 4u, "e1000e.mdio_eee_cleared");
        st.check(mmio.read32(0x00C4u) == 0u && mmio.read32(0x2820u) == 0u, "e1000e.itr_rdtr_zero");
        st.check(mmio.read32(0x5000u) == 0x0300u, "e1000e.pch_rxcsum_on_at_1500");

        // Switch I219-LM to MTU 9000 -> verify 16 KiB RCTL (BSEX|BSIZE=01b|LPE) & PCH RXCSUM errata auto-off!
        st.check(i219.set_mtu(9000u).is_ok(), "e1000e.i219_set_mtu_9000");
        const u32 rctl = mmio.read32(0x0100u);
        st.check((rctl & ((1u << 5) | (1u << 16) | (1u << 25))) == ((1u << 5) | (1u << 16) | (1u << 25)),
                 "e1000e.rctl_16k_lpe");
        st.check(mmio.read32(0x5000u) == 0u, "e1000e.pch_jumbo_rxcsum_errata_disabled");

        Array<u8> jumbo;
        jumbo.resize(9014u, u8{0xA5u});
        st.check(i219.send_frame(jumbo.as_ref()).is_ok(), "e1000e.send_jumbo_9014");
        i219.shutdown();
    }

    // 8. RealtekR8169Device (RTL8168 1GbE & RTL8125 2.5GbE): 12 KiB slot (<= 0x3FFF), EEE off, RMS=9022, FCS strip.
    {
        FakeNicMmio mmio(0x1000u);
        mmio.mdio_realtek_mode = true;
        mmio.write16(0x0A00u, 0x1234u);
        mmio.write16(0x0A02u, 0x5678u);

        RealtekR8169Device r8125{};
        st.check(r8125.init_mmio(pool.alloc, mmio, 0x8125u).is_ok(), "r8125.init_ok");
        st.check(r8125.is_8125_family() && r8125.rx_ring_size() == 1024u, "r8125.ring_1024");
        st.check(mmio.read16(0x0A00u) == 0u && mmio.read16(0x0A02u) == 0u, "r8125.int_miti_v2_zeroed");
        st.check(mmio.mdio_writes >= 6u, "r8125.mdio_eee_1g_25g_cleared");
        st.check(r8125.set_mtu(9000u).is_ok(), "r8125.set_mtu_9000");
        st.check(mmio.read16(0x00DAu) == 9022u, "r8125.rms_9022");

        // Inject 9018-byte wire frame (9014 Ethernet + 4 FCS) into slot 0 and verify FCS strip -> 9014 B.
        const u64 rdb = as<u64>(mmio.read32(0x00E4u)) | (as<u64>(mmio.read32(0x00E8u)) << 32);
        auto* rx_ring = reinterpret_cast<SimRtlDesc*>(as<usize>(rdb));
        st.check((rx_ring[0].opts1 & 0x3FFFu) == 12288u, "r8125.slot_12288_fits_14bit_mask");
        u8* slot0 = reinterpret_cast<u8*>(as<usize>(rx_ring[0].addr));
        mem_set(slot0, 0x3Cu, 9018u);
        rx_ring[0].opts1 = (1u << 29) | (1u << 28) | 9018u; // OWN=0, FS|LS, len=9018 (incl 4B FCS)
        usize got_len = 0u;
        const usize n = r8125.poll_rx_meta([&](const NetRxFrame& rf) { got_len = rf.bytes.size(); }, 16u);
        st.check(n == 1u && got_len == 9014u, "r8125.jumbo_rx_fcs_stripped_9014");
        st.check((rx_ring[0].opts1 & 0x3FFFu) == 12288u && (rx_ring[0].opts1 & (1u << 31)) != 0u,
                 "r8125.slot_rearmed_12288");
        r8125.shutdown();
    }

    // 9. UAC 2.0 topology parser: Clock Selector (0x0B) programmable Clock Source resolution & MOTU M4 profile.
    {
        const u8 uac2_cfg[] = {
            // Configuration descriptor (total length = 128 bytes, 2 interfaces)
            9u, 0x02u, 128u, 0u, 2u, 1u, 0u, 0x80u, 250u,
            // Interface 0, Alt 0: AudioControl (UAC 2.0 protocol = 0x20)
            9u, 0x04u, 0u, 0u, 0u, 0x01u, 0x01u, 0x20u, 0u,
            // CS_INTERFACE AC_HEADER (bcdADC = 0x0200, wTotalLength = 53)
            9u, 0x24u, 0x01u, 0x00u, 0x02u, 0x08u, 53u, 0u, 0u,
            // CLOCK_SOURCE #10 (external read-only clock: bmControls = 0x01 -> no write freq control)
            8u, 0x24u, 0x0Au, 10u, 0x00u, 0x01u, 0u, 0u,
            // CLOCK_SOURCE #11 (internal programmable crystal: bmControls = 0x03 -> RW freq control)
            8u, 0x24u, 0x0Au, 11u, 0x01u, 0x03u, 0u, 0u,
            // CLOCK_SELECTOR #20 (2 pins: pin1=#10, pin2=#11, bmControls = 0x03 writable)
            9u, 0x24u, 0x0Bu, 20u, 2u, 10u, 11u, 0x03u, 0u,
            // INPUT_TERMINAL #1 (USB streaming, bCSourceID = 20 -> Clock Selector, 4 channels)
            17u, 0x24u, 0x02u, 1u, 0x01u, 0x01u, 0u, 20u, 4u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            // OUTPUT_TERMINAL #2 (Speaker, bSourceID = 1, bCSourceID = 20)
            12u, 0x24u, 0x03u, 2u, 0x01u, 0x03u, 0u, 1u, 20u, 0u, 0u, 0u,
            // Interface 1, Alt 0: AudioStreaming zero-bandwidth
            9u, 0x04u, 1u, 0u, 0u, 0x01u, 0x02u, 0x20u, 0u,
            // Interface 1, Alt 1: AudioStreaming 4ch 24-in-32-bit Async OUT
            9u, 0x04u, 1u, 1u, 1u, 0x01u, 0x02u, 0x20u, 0u,
            // AS_GENERAL (bTerminalLink = 1, PCM Type I, 4 channels)
            16u, 0x24u, 0x01u, 1u, 0u, 0x01u, 0x01u, 0u, 0u, 0u, 4u, 0u, 0u, 0u, 0u, 0u,
            // FORMAT_TYPE I (subslot = 4 bytes, 24-bit resolution)
            6u, 0x24u, 0x02u, 0x01u, 4u, 24u,
            // Endpoint 0x01 Isoch Async OUT, MPS = 192, bInterval = 1
            7u, 0x05u, 0x01u, 0x05u, 192u, 0u, 1u,
        };
        auto parsed_cfg = parse_usb_configuration(ByteRef(uac2_cfg, sizeof(uac2_cfg)));
        st.check(parsed_cfg.is_ok(), "uac2.parse_usb_cfg");
        if (parsed_cfg.is_ok()) {
            UsbDeviceRecord rec{};
            rec.speed = UsbSpeed::High;
            rec.dev_desc.vendor_id = 0x07FDu;  // MOTU
            rec.dev_desc.product_id = 0x000Bu; // MOTU M4 Gen2
            rec.active_config = parsed_cfg.value();
            rec.raw_config_bytes.resize(sizeof(uac2_cfg));
            mem_copy(rec.raw_config_bytes.data(), uac2_cfg, sizeof(uac2_cfg));

            auto topo_r = parse_usb_audio_topology(rec);
            st.check(topo_r.is_ok(), "uac2.parse_topology_ok");
            if (topo_r.is_ok()) {
                const UsbAudioTopology& topo = topo_r.value();
                st.check(topo.clock_selector_count == 1u && topo.clock_selectors[0].id == 20u &&
                         topo.clock_selectors[0].writable && topo.clock_selectors[0].pin_count == 2u,
                         "uac2.clock_selector_parsed");
                // Must prefer programmable Clock Source #11 over read-only pin #10, and record selector #20!
                st.check(topo.format_count == 1u &&
                         topo.formats[0].clock_id == 11u &&
                         topo.formats[0].clock_selector_id == 20u &&
                         topo.formats[0].supports_rate(48000u) &&
                         !topo.formats[0].supports_rate(8192u),
                         "uac2.clock_selector_prefers_programmable_and_strict_rates");
            }
        }
    }

    // 10. NVIDIA HDMI/DP HDA codec profile (0x10DE) vs Realtek ALC & Intel/AMD HDMI.
    {
        const auto& nv_hdmi = select_hda_codec_profile(0x10DE009Fu); // NVIDIA GA102/AD102 HDMI/DP Audio
        const auto& amd_hdmi = select_hda_codec_profile(0x1002AA01u);
        const auto& alc = select_hda_codec_profile(0x10EC0897u);
        st.check(nv_hdmi.name == "hda-hdmi" && amd_hdmi.name == "hda-hdmi", "hda.nvidia_matched_as_hdmi");
        st.check(alc.name != "hda-hdmi", "hda.realtek_not_hdmi");
    }

    // 11. NVIDIA Turing / Ampere / Ada chip & VRAM classification + NVDisplay takeover, flip, VSync, and 64x64 cursor.
    {
        // PMC_BOOT_0 decoding & datacenter compute-only exclusion
        const auto boot_tu106 = parse_nvidia_pmc_boot0((0x166u << 20) | 0xA1u);
        const auto boot_ga104 = parse_nvidia_pmc_boot0((0x174u << 20) | 0xA1u);
        const auto boot_ad102 = parse_nvidia_pmc_boot0((0x192u << 20) | 0xA1u);
        const auto boot_ga100 = parse_nvidia_pmc_boot0((0x170u << 20) | 0xA1u);
        st.check(boot_tu106.has_value() && boot_tu106.value().arch == NvidiaArch::Turing &&
                 boot_tu106.value().core_class == 0xC57Du && boot_tu106.value().window_class == 0xC57Eu &&
                 boot_tu106.value().firmware_dir == "tu106",
                 "nv.boot0_tu106");
        st.check(boot_ga104.has_value() && boot_ga104.value().arch == NvidiaArch::Ampere &&
                 boot_ga104.value().core_class == 0xC67Du && boot_ga104.value().window_class == 0xC67Eu,
                 "nv.boot0_ga104");
        st.check(boot_ad102.has_value() && boot_ad102.value().arch == NvidiaArch::Ada &&
                 boot_ad102.value().core_class == 0xC77Du && boot_ad102.value().window_class == 0xC67Eu,
                 "nv.boot0_ad102");
        st.check(!boot_ga100.has_value() && !parse_nvidia_pmc_boot0(0u).has_value(),
                 "nv.boot0_rejects_headless_ga100");

        // PCI ID classification across GTX 16, RTX 20, RTX 30, RTX 40
        st.check(classify_nvidia_gpu_pci_id(0x10DEu, 0x21C4u).has_value(), "nv.pci_gtx1660s");
        st.check(classify_nvidia_gpu_pci_id(0x10DEu, 0x1F08u).has_value(), "nv.pci_rtx2060");
        st.check(classify_nvidia_gpu_pci_id(0x10DEu, 0x2484u).has_value(), "nv.pci_rtx3070");
        st.check(classify_nvidia_gpu_pci_id(0x10DEu, 0x2684u).has_value(), "nv.pci_rtx4090");
        st.check(!classify_nvidia_gpu_pci_id(0x10DEu, 0x20B0u).has_value(), "nv.pci_rejects_a100");
        st.check(!classify_nvidia_gpu_pci_id(0x8086u, 0x2684u).has_value(), "nv.pci_rejects_wrong_vendor");

        class FakeNvidiaBar0 final : public GpuMmioIo {
        public:
            FakeNvidiaBar0() noexcept { m_regs.resize(0xC00000u, u8{0}); } // 12 MiB covers 0xB80F40 BAR1_BLOCK

            [[nodiscard]] u32 read32(usize offset) const noexcept override {
                if (offset + 4u > m_regs.size()) return 0u;
                u32 v = 0u;
                mem_copy(&v, m_regs.data() + offset, sizeof(v));
                return v;
            }

            void write32(usize offset, u32 value) noexcept override {
                if (offset + 4u > m_regs.size()) return;
                ++write_seq;
                // Simulate VBIOS display ownership release at 0x6254E8 when bit 0 is cleared
                if (offset == 0x6254E8u && (value & 1u) == 0u) {
                    value &= ~0x02u;
                }
                // Simulate BAR1 flush (0x070000) completing immediately (bit 1 cleared)
                if (offset == 0x070000u && (value & 1u) != 0u) {
                    ++bar1_flushes;
                    value &= ~0x02u;
                }
                // Simulate W1C on NVDisplay exception status registers (0x61184C, 0x611850, 0x611854)
                if (offset == 0x61184Cu || offset == 0x611850u || offset == 0x611854u) {
                    u32 cur = 0u;
                    mem_copy(&cur, m_regs.data() + offset, sizeof(cur));
                    value = cur & ~value;
                    mem_copy(m_regs.data() + offset, &value, sizeof(value));
                    return;
                }
                if (offset == 0x680000u && value > 0u) {
                    if (first_core_put_seq == 0u) first_core_put_seq = write_seq;
                    // Auto-advance Core GET (0x680004) to match PUT
                    mem_copy(m_regs.data() + 0x680004u, &value, sizeof(value));
                }
                if (offset == 0x693000u && value > 0u) {
                    if (first_wndw3_put_seq == 0u) first_wndw3_put_seq = write_seq;
                    mem_copy(m_regs.data() + 0x693004u, &value, sizeof(value));
                }
                if (offset == 0x695000u && value > 0u) {
                    ++sec_wndw5_kicks;
                    mem_copy(m_regs.data() + 0x695004u, &value, sizeof(value));
                }
                mem_copy(m_regs.data() + offset, &value, sizeof(value));
            }

            [[nodiscard]] u16 read16(usize offset) const noexcept override {
                if (offset + 2u > m_regs.size()) return 0u;
                u16 v = 0u;
                mem_copy(&v, m_regs.data() + offset, sizeof(v));
                return v;
            }
            void write16(usize offset, u16 value) noexcept override {
                if (offset + 2u > m_regs.size()) return;
                mem_copy(m_regs.data() + offset, &value, sizeof(value));
            }
            [[nodiscard]] u8 read8(usize offset) const noexcept override {
                return (offset < m_regs.size()) ? m_regs[offset] : 0u;
            }
            void write8(usize offset, u8 value) noexcept override {
                if (offset < m_regs.size()) m_regs[offset] = value;
            }
            void udelay(u32) const noexcept override {}
            [[nodiscard]] usize window_size() const noexcept override { return m_regs.size(); }

            void seed_raw32(usize offset, u32 value) noexcept {
                if (offset + 4u <= m_regs.size()) {
                    mem_copy(m_regs.data() + offset, &value, sizeof(value));
                }
            }

            u32 bar1_flushes = 0u;
            u32 write_seq = 0u;
            u32 first_core_put_seq = 0u;
            u32 first_wndw3_put_seq = 0u;
            u32 sec_wndw5_kicks = 0u;

        private:
            Array<u8> m_regs{};
        };

        FakeNvidiaBar0 nv_mmio{};
        // 1) Secondary headless/Optimus dGPU with no active head must return NotFound when require_active_head=true.
        nv_mmio.write32(0x000000u, (0x192u << 20) | 0xA1u); // AD102
        nv_mmio.write32(0x1183A4u, 24576u);                 // 24 GiB VRAM
        st.check(query_nvidia_vram_bytes(nv_mmio, NvidiaArch::Ada) == (24576ULL << 20), "nv.vram_24gib_ada");
        {
            NvidiaDisplayDevice headless{};
            NvidiaDisplayInitOptions hopts{};
            hopts.require_active_head = true;
            st.check(headless.init_mmio(pool.alloc, nv_mmio, {}, 0u, 0x2684u, hopts).code == ErrorCode::NotFound,
                     "nv.headless_optimus_dgpu_skipped");
        }

        // 2) Pre-seed UEFI GOP state on Head 1, SOR 1, Window 3 at 1920x1080 (pitch 7680) + BAR1 Visible VRAM,
        //    plus a stale secondary UEFI splash Window 5 also armed on Head 1 that must be detached & quiesced.
        nv_mmio.write32(0x610060u, 0x00000F0Fu); // 4 heads, 4 SORs
        nv_mmio.write32(0x610064u, 0x000000FFu); // 8 windows
        nv_mmio.write32(0x6254E8u, 0x00000003u); // VBIOS owns display initially
        nv_mmio.write32(0x610630u, 0x000B0000u); // Core channel idle state
        nv_mmio.write32(0x610664u + 3u * 4u, 0x00040000u); // Window 3 idle state
        nv_mmio.write32(0x610664u + 5u * 4u, 0x00040000u); // Window 5 idle state
        nv_mmio.write32(0x611800u + 1u * 4u, 0x04u);       // Head 1 VBLANK latch ready for Core commit
        nv_mmio.write32(0x688300u + 1u * 0x20u, (1u << 1) | (8u << 8)); // SOR1 owned by HEAD1 (DP_A)
        nv_mmio.write32(0x68A04Cu + 1u * 0x400u, (1080u << 16) | 1920u); // HEAD1 armed viewport 1920x1080
        nv_mmio.write32(0x689000u + 3u * 0x80u, 1u);                     // WINDOW3 owned by HEAD1 (primary)
        nv_mmio.write32(0x690A24u + 3u * 0x1000u, (1080u << 16) | 1920u);
        nv_mmio.write32(0x690A30u + 3u * 0x1000u, 7680u >> 6);           // 120 * 64B = 7680
        nv_mmio.write32(0x690A40u + 3u * 0x1000u, 0xCAFE0001u);          // Armed UEFI ISO handle
        nv_mmio.write32(0x690A60u + 3u * 0x1000u, 0x00200000u >> 8);     // Boot FB at +2 MiB in VRAM
        nv_mmio.write32(0x689000u + 5u * 0x80u, 1u);                     // WINDOW5 secondary UEFI splash on HEAD1
        nv_mmio.write32(0x690A40u + 5u * 0x1000u, 0xCAFE0002u);          // Armed secondary ISO handle -> must detach!
        nv_mmio.write32(0x61C080u + 1u * 0x800u, 1000u);                 // SOR1 eDP PWM period = 1000

        Array<u8> fake_bar1{};
        fake_bar1.resize(32u * 1024u * 1024u, u8{0}); // 32 MiB BAR1 slice
        constexpr u64 kFakeBar1Phys = 0xE0000000ULL;

        NvidiaDisplayDevice nv{};
        NvidiaDisplayInitOptions nopts{};
        nopts.require_active_head = true;
        nopts.boot_fb_phys = kFakeBar1Phys + 0x00200000ULL;
        nopts.scanout_buffers = 2u;
        st.check(nv.init_mmio(pool.alloc,
                              nv_mmio,
                              MutByteRef(fake_bar1.data(), fake_bar1.size()),
                              kFakeBar1Phys,
                              0x2684u,
                              nopts)
                     .is_ok(),
                 "nv.ada_init_ok");
        st.check(nv.backend_kind() == GpuBackendKind::Nvidia, "nv.backend_kind_nvidia");
        st.check(nv.active_head() == 1u && nv.active_window() == 3u && nv.active_sor() == 1u,
                 "nv.discovered_head1_wndw3_sor1");
        st.check(nv.display_width() == 1920u && nv.display_height() == 1080u &&
                 nv.display_fb_info().pitch_bytes == 7680u,
                 "nv.resolution_1920x1080_pitch_7680");
        st.check(nv.using_vram_iso() && nv.scanout_count() == 2u && nv.scanout_gpu_addr(0) == 0u,
                 "nv.vram_iso_double_buffered");
        st.check((nv.inst_mem_phys() & 0xFFFFULL) == 0u &&
                 nv_mmio.read32(0x610010u) == 0x0Bu &&
                 nv_mmio.read32(0x610014u) == as<u32>(nv.inst_mem_phys() >> 16),
                 "nv.inst_mem_64k_aligned_bound");
        st.check((nv_mmio.read32(0x6254E8u) & 0x02u) == 0u &&
                 (nv_mmio.read32(0x610078u) & 0x01u) != 0u,
                 "nv.vbios_claimed_and_sw_caps_locked");
        st.check(nv_mmio.read32(0x6104E0u) == 0x13u &&
                 nv_mmio.read32(0x6104E0u + 4u * 4u) == 0x13u &&
                 nv_mmio.read32(0x6104E0u + 74u * 4u) == 0x01u,
                 "nv.core_wndw3_curs1_channels_started");
        st.check(nv_mmio.first_core_put_seq > 0u &&
                 nv_mmio.first_core_put_seq < nv_mmio.first_wndw3_put_seq,
                 "nv.core_committed_strictly_before_window_kick");
        st.check(nv_mmio.sec_wndw5_kicks == 1u &&
                 (nv_mmio.read32(0x6104E0u + 6u * 4u) & 0x03u) == 0u,
                 "nv.secondary_uefi_splash_wndw5_detached_and_quiesced");

        // Test atomic page flip to buffer 1 (with VBlank latch set on Head 1)
        nv_mmio.write32(0x611800u + 1u * 4u, 0x04u); // Head 1 VBLANK pending
        const u32 put_before_flip = nv_mmio.read32(0x690000u + 3u * 0x1000u);
        const u32 flushes_before = nv_mmio.bar1_flushes;
        st.check(nv.flip_scanout(1u, true).is_ok() && nv.active_scanout_index() == 1u,
                 "nv.flip_scanout_buf1_ok");
        st.check(nv_mmio.read32(0x690000u + 3u * 0x1000u) > put_before_flip &&
                 nv_mmio.bar1_flushes > flushes_before,
                 "nv.flip_kicked_wndw3_put_and_flushed_bar1");

        // Test 64x64 hardware cursor upload & PIO movement on Head 1 (Cursor chid = 74 -> user 0x6D9000)
        StaticArray<u32, 64u * 64u> cur_px{};
        cur_px[0] = 0xFF112233u;
        const u32 core_put_before_cur = nv_mmio.read32(0x680000u);
        nv.display_set_cursor_image(cur_px.data(), 4u, 7u, 320u, 240u, true);
        st.check(nv_mmio.read32(0x680000u) > core_put_before_cur, "nv.cursor_committed_on_core");
        st.check(nv_mmio.read32(0x690000u + 73u * 0x1000u + 0x0208u) == ((240u << 16) | 320u) &&
                 nv_mmio.read32(0x690000u + 73u * 0x1000u + 0x0200u) == 1u,
                 "nv.cursor_pio_positioned_320_240");

        const u32 core_put_after_cur = nv_mmio.read32(0x680000u);
        nv.display_move_cursor(500u, 600u, true);
        st.check(nv_mmio.read32(0x680000u) == core_put_after_cur &&
                 nv_mmio.read32(0x690000u + 73u * 0x1000u + 0x0208u) == ((600u << 16) | 500u),
                 "nv.cursor_fast_pio_move_without_core_push");

        // Test SOR1 backlight PWM control
        st.check(nv.display_set_backlight_percent(50u).is_ok() &&
                 nv.display_backlight_percent() == 50u &&
                 nv_mmio.read32(0x61C084u + 1u * 0x800u) == (0x80000000u | 500u),
                 "nv.sor1_backlight_pwm_50pct");

        // Inject a Window 3 channel exception latch and verify flip acknowledges FE_EXCEPT + W1C
        nv_mmio.seed_raw32(0x61184Cu, 1u << 3);
        st.check(nv.flip_scanout(0u, false).is_ok() &&
                 nv.channel_exception_count() == 1u &&
                 nv_mmio.read32(0x61184Cu) == 0u &&
                 nv_mmio.read32(0x611020u + 4u * 12u) == 0x90000000u,
                 "nv.fe_except_acknowledged_and_cleared");
        nv.shutdown();

        // 3) Verify Virtual BAR1 VMM guard (0xB80F40 bit 31 = 1): even when a 32 MiB BAR1 slice is provided,
        //    driver must detect UEFI Virtual BAR1 VMM and automatically switch to Coherent Host DMA ISO!
        nv_mmio.write32(0xB80F40u, 0x80012345u); // BAR1 Virtual VMM active!
        nv_mmio.write32(0x690A40u + 5u * 0x1000u, 0u);
        nv_mmio.write32(0x611800u + 1u * 4u, 0x04u);
        st.check(nv.init_mmio(pool.alloc,
                              nv_mmio,
                              MutByteRef(fake_bar1.data(), fake_bar1.size()),
                              kFakeBar1Phys,
                              0x2684u,
                              nopts)
                     .is_ok(),
                 "nv.virtual_bar1_vmm_init_ok");
        st.check(nv.bar1_virtual_vmm_detected() && !nv.using_vram_iso(),
                 "nv.virtual_bar1_vmm_forces_safe_host_dma_iso");
        nv.shutdown();

        // 4) Verify Turing (TU106) VRAM query (8 GiB via 0x100CE0) & Host-DMA fallback when BAR1 is unmapped.
        nv_mmio.write32(0xB80F40u, 0u);
        nv_mmio.write32(0x000000u, (0x166u << 20) | 0xA1u); // TU106
        nv_mmio.write32(0x100CE0u, (8u << 4) | 10u);        // lmag=8, lsca=10 -> 8 << 30 = 8 GiB
        nv_mmio.write32(0x611800u + 1u * 4u, 0x04u);
        st.check(query_nvidia_vram_bytes(nv_mmio, NvidiaArch::Turing) == (8ULL << 30), "nv.vram_8gib_turing");
        st.check(nv.init_mmio(pool.alloc, nv_mmio, {}, 0u, 0x1F02u, nopts).is_ok() &&
                 !nv.using_vram_iso() && nv.chip_info().arch == NvidiaArch::Turing,
                 "nv.turing_host_dma_fallback_ok");
        nv.shutdown();
    }

    // 12. NVIDIA Multi-Process Compute Driver (Turing / Ampere / Ada / Blackwell RTX 5080 Laptop):
    //     BOOT_42, 49-bit MMU (2 MiB Huge PTEs), RISC-V GSP-RM Radix3 + VRPC, 128-bit SASS,
    //     and all 7 "Compute & AI-Ready Gate" tests (DMA overlap, FFT/IFFT, SGEMM/DGEMM, dp4a,
    //     multi-process zero-copy share, cooperative Reclaimable eviction, & isolated Per-Context TDR).
    {
        // A) Blackwell NV_PMC_BOOT_42 (`0x000A00`) & RTX 5080 Laptop (`0x2C59` = GB203) classification
        const auto boot_gb203 = parse_nvidia_pmc_boot(0x000000A1u, (0x1B3u << 20) | (0xA1u << 12));
        st.check(boot_gb203.has_value() &&
                 boot_gb203.value().arch == NvidiaArch::Blackwell &&
                 boot_gb203.value().chipset == 0x1B3u &&
                 boot_gb203.value().compute_class == 0xCBC0u &&
                 boot_gb203.value().copy_class == 0xC9B5u &&
                 boot_gb203.value().sm_version == 120u &&
                 boot_gb203.value().firmware_dir == "gb203",
                 "nv_comp.boot42_blackwell_gb203");
        const auto pci_5080m = classify_nvidia_gpu_pci_id(0x10DEu, 0x2C59u);
        const auto pci_5090 = classify_nvidia_gpu_pci_id(0x10DEu, 0x2B85u);
        st.check(pci_5080m.has_value() && pci_5080m.value().arch == NvidiaArch::Blackwell &&
                 pci_5080m.value().sm_version == 120u &&
                 pci_5090.has_value() && pci_5090.value().chipset == 0x1B2u,
                 "nv_comp.pci_rtx5080_laptop_and_rtx5090");

        // B) Direct 49-bit 5-level `NvidiaMmu49` (`PDE3..Dual-PDE0..PTE4K`) & `NV_RAMIN` verification
        {
            NvidiaMmu49 mmu{};
            st.check(mmu.init(pool.alloc).is_ok() && mmu.pdb_phys() != 0u, "nv_comp.mmu49_init");
            const u64 va_2m = mmu.alloc_va_range(4ULL << 20, NvidiaMmu49::kPageSize2M);
            st.check((va_2m & (NvidiaMmu49::kPageSize2M - 1ULL)) == 0ULL, "nv_comp.mmu49_2m_va_aligned");
            st.check(mmu.map_huge_2m(va_2m, 0x0000000240000000ULL, 2u, NvidiaMmuAperture::VidMem, true).is_ok(),
                     "nv_comp.mmu49_map_huge_2m");
            const auto tr_2m = mmu.translate(va_2m + 0x123456ULL);
            st.check(tr_2m.has_value() &&
                     tr_2m.value().is_huge_2m &&
                     tr_2m.value().aperture == NvidiaMmuAperture::VidMem &&
                     tr_2m.value().writable &&
                     !tr_2m.value().privileged &&
                     tr_2m.value().phys_addr == (0x0000000240000000ULL + 0x123456ULL),
                     "nv_comp.mmu49_translate_huge_2m_non_priv");

            const u64 va_4k = mmu.alloc_va_range(8192ULL, NvidiaMmu49::kPageSize4K);
            st.check(mmu.map_pages_4k(va_4k, 0x0000000180004000ULL, 2u, NvidiaMmuAperture::SysMemCoherent, false).is_ok(),
                     "nv_comp.mmu49_map_4k_ro_sysmem");
            const auto tr_4k = mmu.translate(va_4k + 0x1500ULL);
            st.check(tr_4k.has_value() &&
                     !tr_4k.value().is_huge_2m &&
                     tr_4k.value().aperture == NvidiaMmuAperture::SysMemCoherent &&
                     !tr_4k.value().writable &&
                     !tr_4k.value().privileged &&
                     tr_4k.value().phys_addr == (0x0000000180004000ULL + 0x1500ULL),
                     "nv_comp.mmu49_translate_4k_sysmem");

            StaticArray<u8, 4096> ramin{};
            mmu.format_ramin_instance_block(ramin.as_mut_ref(), 0x12345000ULL, va_4k, 512u);
            u32 pdb_lo = 0u;
            mem_copy(&pdb_lo, ramin.data() + 0x0200u, 4u);
            st.check((pdb_lo & 0x00000C00u) == 0x00000C00u, "nv_comp.ramin_ver2_pt_and_64k_bigpage_bits");

            // Verify 4 KiB PTE4K leaf reclamation + GPU VA free-list reuse across 100 alloc/free cycles
            // with ZERO growth in `allocated_table_pages()`, plus adjacent VA span coalescing!
            const usize tables_before_free = mmu.allocated_table_pages();
            bool cycle_ok = true;
            for (u32 cyc = 0u; cyc < 100u; ++cyc) {
                mmu.unmap_range(va_4k, 8192ULL);
                mmu.free_va_range(va_4k, 8192ULL);
                if (mmu.free_table_page_count() < 1u) { cycle_ok = false; break; }
                const u64 reused = mmu.alloc_va_range(8192ULL, NvidiaMmu49::kPageSize4K);
                if (reused != va_4k ||
                    !mmu.map_pages_4k(reused, 0x0000000190000000ULL, 2u, NvidiaMmuAperture::VidMem, true).is_ok() ||
                    mmu.allocated_table_pages() != tables_before_free) {
                    cycle_ok = false;
                    break;
                }
            }
            st.check(cycle_ok, "nv_comp.mmu49_100_cycles_reused_va_and_pte4k_zero_leak");

            // Now free both `va_2m` and `va_4k` and verify they coalesce into 1 contiguous free VA span!
            mmu.unmap_range(va_2m, 4ULL << 20);
            mmu.free_va_range(va_2m, 4ULL << 20);
            mmu.unmap_range(va_4k, 8192ULL);
            mmu.free_va_range(va_4k, 8192ULL);
            st.check(!mmu.translate(va_2m).has_value() && mmu.free_va_span_count() == 1u,
                     "nv_comp.mmu49_unmap_and_coalesce_adjacent_va_spans");
            mmu.shutdown();
        }

        // C) 128-bit NVIDIA SASS compiler & scoreboard validator across SM75 / SM86 / SM89 / SM120
        {
            GpuIrModule mod{};
            mod.stage = GpuShaderStage::Compute;
            mod.workgroup_size[0] = 32u;
            mod.shared_mem_bytes = 256u;
            const u32 r_tid = mod.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
            const u32 r_rev = mod.alloc_vreg(GpuIrType{GpuIrBase::UInt, 1u, 1u, 0u});
            const u32 r_val = mod.alloc_vreg(GpuIrType{GpuIrBase::Float, 1u, 1u, 0u});
            const u32 r_sum = mod.alloc_vreg(GpuIrType{GpuIrBase::Float, 1u, 1u, 0u});
            const u32 r_d0 = mod.alloc_vreg(GpuIrType{GpuIrBase::Float64, 1u, 1u, 0u});
            const u32 r_dp = mod.alloc_vreg(GpuIrType{GpuIrBase::Int, 1u, 1u, 0u});

            auto emit_ir = [&](GpuIrOp op, GpuIrBase b, u32 dst, u32 s0 = kGpuIrNoReg, u32 s1 = kGpuIrNoReg, u32 s2 = kGpuIrNoReg) noexcept {
                GpuIrInst in{};
                in.op = op;
                in.type = GpuIrType{b, 1u, 1u, 0u};
                in.dst = dst;
                in.src[0] = s0;
                in.src[1] = s1;
                in.src[2] = s2;
                mod.insts.push_back(in);
            };
            const u32 r_c1 = mod.alloc_vreg(GpuIrType{GpuIrBase::Float, 1u, 1u, 0u});
            emit_ir(GpuIrOp::LoadLocalId, GpuIrBase::UInt, r_tid);
            emit_ir(GpuIrOp::ImmFloat, GpuIrBase::Float, r_c1);
            emit_ir(GpuIrOp::BitReverseU32, GpuIrBase::UInt, r_rev, r_tid);
            emit_ir(GpuIrOp::BufferLoadU32, GpuIrBase::Float, r_val, r_tid);
            emit_ir(GpuIrOp::SharedStoreU32, GpuIrBase::UInt, kGpuIrNoReg, r_tid, r_val);
            emit_ir(GpuIrOp::WorkgroupBarrier, GpuIrBase::Void, kGpuIrNoReg);
            emit_ir(GpuIrOp::SharedLoadU32, GpuIrBase::Float, r_val, r_tid);
            // Put `r_val` (`LDS` B2 barrier) strictly in `src1` (`r_c1 + r_val`) to verify `src1` scoreboard wait!
            emit_ir(GpuIrOp::Add, GpuIrBase::Float, r_val, r_c1, r_val);
            emit_ir(GpuIrOp::SubgroupAddF32, GpuIrBase::Float, r_sum, r_val);
            emit_ir(GpuIrOp::F2D, GpuIrBase::Float64, r_d0, r_sum);
            emit_ir(GpuIrOp::Fma, GpuIrBase::Float64, r_d0, r_d0, r_d0, r_d0);
            emit_ir(GpuIrOp::IDot4S8, GpuIrBase::Int, r_dp, r_tid, r_rev, r_tid);
            emit_ir(GpuIrOp::BufferStoreU32, GpuIrBase::UInt, kGpuIrNoReg, r_tid, r_sum);

            const u32 sms[4]{75u, 86u, 89u, 120u};
            bool all_sms_ok = true;
            for (usize si = 0u; si < 4u; ++si) {
                auto kr = compile_nvidia_sass_compute(mod, sms[si]);
                if (!kr.is_ok()) { all_sms_ok = false; break; }
                auto vr = validate_nvidia_sass_kernel(kr.value());
                if (!vr.is_ok() || !vr.value().has_exit || !vr.value().has_bra_self_padding ||
                    vr.value().fp64_alu_count == 0u || vr.value().dp4a_count == 0u ||
                    vr.value().shared_mem_count < 2u || vr.value().barrier_sync_count != 1u ||
                    vr.value().shuffle_count == 0u ||
                    vr.value().carry_hi_add_count < 2u || vr.value().scoreboard_wait_count == 0u) {
                    all_sms_ok = false;
                    break;
                }
            }
            st.check(all_sms_ok, "nv_comp.sass_sm75_sm86_sm89_sm120_64bit_carry_and_src1_scoreboard_valid");
        }

        // D) Full Hardware MMIO + RISC-V GSP-RM Firmware + 7 "Compute & AI-Ready Gate" Tests on RTX 5080 Laptop (GB203)
        class FakeNvidiaComputeBar0 final : public GpuMmioIo {
        public:
            FakeNvidiaComputeBar0() noexcept { m_regs.resize(0x900000u, u8{0}); }

            [[nodiscard]] u32 read32(usize offset) const noexcept override {
                if (offset + 4u > m_regs.size()) return 0u;
                u32 v = 0u;
                mem_copy(&v, m_regs.data() + offset, sizeof(v));
                return v;
            }

            void write32(usize offset, u32 value) noexcept override {
                if (offset + 4u > m_regs.size()) return;
                // Simulate real silicon PLM Level-3 protection on WPR2 (`0x1FA824`/`0x1FA828`):
                // direct host CPU writes are silently ignored by silicon!
                if ((offset == 0x1FA824u || offset == 0x1FA828u) && !sec2_wpr_unlocked) {
                    ++blocked_plm_wpr_writes;
                    return;
                }
                // Heavy-Secure `NV_PSEC` (`SEC2` Falcon @ `0x840000`):
                // DMA command (`0x840118`) completes immediately (clears BUSY bit 1)
                if (offset == 0x840118u) {
                    ++sec2_imem_blocks;
                    value &= ~0x02u;
                }
                // `NV_PSEC` STARTCPU (`0x840100` bit 1): executes HS `booter_load`, configures PLM WPR2, and sets HALTED (`0x10`)!
                if (offset == 0x840100u && (value & 0x02u) != 0u) {
                    ++sec2_starts;
                    sec2_wpr_unlocked = true;
                    const u64 mb0 = as<u64>(read32(0x840040u));
                    const u64 mb1 = as<u64>(read32(0x840044u));
                    const u64 meta_pa = mb0 | (mb1 << 32);
                    if (meta_pa != 0ULL) {
                        const auto* meta_u64 = reinterpret_cast<const u64*>(as<usize>(meta_pa));
                        if (meta_u64[0] == NvidiaGspClient::kWprMetaMagic) {
                            const u32 wpr_lo = as<u32>((meta_u64[6] >> 12) << 4) | 1u;
                            const u32 wpr_hi = as<u32>((meta_u64[7] >> 12) << 4);
                            mem_copy(m_regs.data() + 0x1FA824u, &wpr_lo, 4u);
                            mem_copy(m_regs.data() + 0x1FA828u, &wpr_hi, 4u);
                        }
                    }
                    value = (value & ~0x02u) | 0x10u; // HALTED = completed cleanly
                }
                // MMU TLB invalidate (0x100CBC) auto-completes (clears trigger bit 31)
                if (offset == 0x100CBCu && (value & 0x80000000u) != 0u) {
                    ++tlb_flushes;
                    value &= ~0x80000000u;
                }
                // Usermode channel doorbell (`0x810090` NV_USERMODE_NOTIFY_CHANNEL_PENDING)
                if (offset == 0x810090u) {
                    ++doorbells;
                    last_token = value;
                }
                // GSP-RM Command Queue write doorbell (`0x110C00`)
                if (offset == 0x110C00u) {
                    ++gsp_cmd_kicks;
                }
                // GSP-RM RISC-V STARTCPU (`0x110100` bit 1): requires WPR2 valid bit (`0x1FA824 & 1`)!
                if (offset == 0x110100u && (value & 0x02u) != 0u && (read32(0x1FA824u) & 1u) != 0u) {
                    ++gsp_cpu_starts;
                    const u64 mb_lo = as<u64>(read32(0x110040u));
                    const u64 mb_hi = as<u64>(read32(0x110044u));
                    const u64 wpr_meta_phys = mb_lo | (mb_hi << 32);
                    if (wpr_meta_phys != 0ULL) {
                        const auto* meta_u64 = reinterpret_cast<const u64*>(as<usize>(wpr_meta_phys));
                        if (meta_u64[0] == NvidiaGspClient::kWprMetaMagic && meta_u64[5] != 0ULL) {
                            auto* stat_ring = reinterpret_cast<u8*>(as<usize>(meta_u64[5]));
                            struct InitDoneHdr {
                                u32 auth0;
                                u32 auth1;
                                u32 csum;
                                u32 seq;
                                u32 elems;
                                u32 magic;
                                u32 func;
                                u32 len;
                            } evt{0u, 0u, 0u, 1u, 1u, NvidiaGspClient::kVrpcMagic, NvidiaGspClient::kEventGspInitDone, 0u};
                            mem_copy(stat_ring + 4096u, &evt, sizeof(evt));
                        }
                    }
                }
                mem_copy(m_regs.data() + offset, &value, sizeof(value));
            }

            void udelay(u32) const noexcept override {}
            [[nodiscard]] usize window_size() const noexcept override { return m_regs.size(); }

            bool sec2_wpr_unlocked = false;
            u32 blocked_plm_wpr_writes = 0u;
            u32 sec2_imem_blocks = 0u;
            u32 sec2_starts = 0u;
            u32 tlb_flushes = 0u;
            u32 doorbells = 0u;
            u32 last_token = 0u;
            u32 gsp_cmd_kicks = 0u;
            u32 gsp_cpu_starts = 0u;

        private:
            Array<u8> m_regs{};
        };

        // Build a synthetic 12 KiB (3-page) RISC-V ELF64 GSP firmware image (`\x7FELF`, ELFCLASS64=2, EM_RISCV=243)
        Array<u8> fake_gsp_elf{};
        fake_gsp_elf.resize(12288u, u8{0xA5u});
        fake_gsp_elf[0] = 0x7Fu;
        fake_gsp_elf[1] = 'E';
        fake_gsp_elf[2] = 'L';
        fake_gsp_elf[3] = 'F';
        fake_gsp_elf[4] = 2u;   // ELFCLASS64
        fake_gsp_elf[5] = 1u;   // ELFDATA2LSB
        const u16 em_riscv = 243u;
        mem_copy(fake_gsp_elf.data() + 18u, &em_riscv, sizeof(em_riscv));

        FakeNvidiaComputeBar0 cbar0{};
        cbar0.write32(0x000000u, 0x000000A1u);                       // Extended BOOT_42 marker in BOOT_0
        cbar0.write32(0x000A00u, (0x1B3u << 20) | (0xA1u << 12));    // GB203 (Blackwell)
        cbar0.write32(0x1183A4u, 16384u);                            // 16 GiB GDDR7 VRAM

        // Verify standalone `NvidiaGspRadix3` builds 3 leaf pages for our 12 KiB RISC-V image
        {
            NvidiaGspRadix3 r3{};
            st.check(r3.build(pool.alloc, ByteRef(fake_gsp_elf.data(), fake_gsp_elf.size())).is_ok() &&
                     r3.leaf_page_count() == 3u && r3.root_phys() != 0u,
                     "nv_comp.gsp_radix3_3pages_built");
        }

        // Initialize `NvidiaComputeDevice` as a dedicated headless dGPU (`RTX 5080 Laptop 0x2C59`)
        // alongside an active iGPU display, and register it into `global_gpu_compute_registry()` via `CMDECK_ABI`!
        Array<u8> fake_booter_hs{};
        fake_booter_hs.resize(1024u, u8{0x5Cu}); // 4 x 256B Heavy-Secure SEC2 `booter_load` blocks

        global_gpu_compute_registry().clear();
        NvidiaComputeDevice nv_comp{};
        NvidiaComputeInitOptions copts{};
        copts.shares_engine_with_ui = false; // Headless dGPU while Intel Xe iGPU drives display!
        copts.reserved_display_bytes = 0u;
        copts.gsp_firmware_blob = ByteRef(fake_gsp_elf.data(), fake_gsp_elf.size());
        copts.booter_load_blob = ByteRef(fake_booter_hs.data(), fake_booter_hs.size());
        copts.allow_simulated_gsp = false; // Require real SEC2 WPR2 unlock + RISC-V GSP_INIT_DONE VRPC!
        copts.enable_host_execution_mirror = true;

        st.check(nv_comp.init_mmio(pool.alloc, cbar0, {}, 0u, 0x2C59u, copts).is_ok(),
                 "nv_comp.rtx5080_headless_init_ok");
        st.check(nv_comp.native_self_test_passed() &&
                 nv_comp.gsp_client().is_ready() &&
                 nv_comp.gsp_client().is_sec2_booter_executed() &&
                 nv_comp.gsp_client().is_hardware_gsp_booted() &&
                 cbar0.sec2_starts == 1u &&
                 cbar0.sec2_imem_blocks == 4u &&
                 cbar0.gsp_cpu_starts == 1u &&
                 cbar0.gsp_cmd_kicks >= 3u,
                 "nv_comp.sec2_hs_booter_wpr2_and_gsp_riscv_verified");

        const auto reg_idx = global_gpu_compute_registry().register_adapter(nv_comp.make_abi_ops());
        st.check(reg_idx.is_ok() && global_gpu_compute_registry().adapter_count() == 1u,
                 "nv_comp.registered_in_compute_hal_via_cmdeck_abi");
        const auto pref = global_gpu_compute_registry().select_preferred_compute_adapter(true);
        st.check(pref.has_value(), "nv_comp.preferred_fp64_adapter_selected");
        const GpuComputeAdapter hal = pref.value();

        // GATE 1: Topology, Caps, 2 MiB Huge Pages, Quotas, & Cooperative `Reclaimable` VRAM Eviction
        const auto caps_res = hal.query_caps();
        st.check(caps_res.is_ok() &&
                 caps_res.value().backend == GpuBackendKind::Nvidia &&
                 caps_res.value().arch_code == 120u &&
                 !caps_res.value().shares_engine_with_ui &&
                 caps_res.value().reserved_display_bytes == 0u &&
                 caps_res.value().total_vram_bytes == (16384ULL << 20) &&
                 caps_res.value().usable_vram_bytes == ((16384ULL - 64ULL) << 20) &&
                 caps_res.value().has_fp64_alu &&
                 caps_res.value().fp64_rate_denom == 64u &&
                 caps_res.value().supports_multi_context &&
                 caps_res.value().supports_preemption &&
                 caps_res.value().supports_buffer_share &&
                 caps_res.value().supports_2m_pages &&
                 caps_res.value().max_optin_shared_mem_bytes >= 65536u,
                 "nv_comp.gate1_caps_and_headless_vram_budget");

        GpuContextCreateDesc cdesc_a{};
        cdesc_a.owner_pid = 101u;
        cdesc_a.priority = GpuContextPriority::Normal;
        cdesc_a.max_vram_quota_bytes = 8ULL << 20; // 8 MiB strict quota for Process A
        const auto ctx_a_res = hal.create_context(cdesc_a);
        st.check(ctx_a_res.is_ok(), "nv_comp.gate1_ctx_a_created");
        const u64 ctx_a = ctx_a_res.value();

        const auto huge_buf = hal.alloc_buffer(ctx_a, 4ULL << 20, GpuAllocFlags::kVram | GpuAllocFlags::kHuge2M);
        st.check(huge_buf.is_ok() && huge_buf.value().page_granularity == (2u << 20),
                 "nv_comp.gate1_2mib_huge_page_allocated");
        const auto huge_tr = nv_comp.debug_translate_va(ctx_a, huge_buf.value().gpu_va);
        st.check(huge_tr.has_value() && huge_tr.value().is_huge_2m && !huge_tr.value().privileged,
                 "nv_comp.gate1_2mib_pde0_verified_in_hw_pt");

        // Allocate 4 MiB Reclaimable cache (hits 8 MiB quota), verify next 2 MiB fails on quota, then reclaim!
        const auto cache_buf = hal.alloc_buffer(
            ctx_a, 4ULL << 20, GpuAllocFlags::kVram | GpuAllocFlags::kHuge2M | GpuAllocFlags::kReclaimableCache);
        st.check(cache_buf.is_ok(), "nv_comp.gate1_reclaimable_cache_allocated");
        st.check(!hal.alloc_buffer(ctx_a, 2ULL << 20, GpuAllocFlags::kVram).is_ok(),
                 "nv_comp.gate1_per_process_vram_quota_enforced");
        const auto rec = hal.reclaim_cache(4ULL << 20);
        st.check(rec.is_ok() && rec.value() == (4ULL << 20),
                 "nv_comp.gate1_cooperative_reclaim_freed_4mib");
        const auto st_after_rec = hal.query_context_stats(ctx_a);
        st.check(st_after_rec.is_ok() && st_after_rec.value().vram_pressure_pending &&
                 st_after_rec.value().reclaimable_vram_bytes == 0u,
                 "nv_comp.gate1_vram_pressure_flagged_on_ctx_a");
        st.check(hal.free_buffer(ctx_a, huge_buf.value().buffer_id).is_ok(), "nv_comp.gate1_free_huge_ok");

        // GATE 2 & 3: Async DMA `Transfer` <-> `Compute` 64-bit `TimelineFence` + 64-pt Complex64 `FFT -> IFFT`
        GpuContextCreateDesc cdesc_k{};
        cdesc_k.owner_pid = 0u; // Ring-0 numkit kernel context
        cdesc_k.priority = GpuContextPriority::Interactive;
        const u64 ctx_k = hal.create_context(cdesc_k).value();

        constexpr u32 kFftN = 64u;
        StaticArray<f32, kFftN * 2u> fft_host_in{};
        StaticArray<f32, kFftN * 2u> fft_host_out{};
        for (u32 i = 0u; i < kFftN; ++i) {
            const f32 t = as<f32>(i) / as<f32>(kFftN);
            fft_host_in[i * 2u + 0u] = 1.5f + 0.75f * as<f32>(i % 8u) - 0.2f * t;
            fft_host_in[i * 2u + 1u] = -0.5f + 0.125f * as<f32>(i % 5u);
        }

        const auto shm_in = hal.import_host_memory(
            ctx_k, 0x10000000ULL, fft_host_in.data(), sizeof(fft_host_in), GpuAllocFlags::kReadOnly);
        const auto shm_out = hal.import_host_memory(
            ctx_k, 0x10002000ULL, fft_host_out.data(), sizeof(fft_host_out), GpuAllocFlags::kNone);
        const auto vram_t0 = hal.alloc_buffer(ctx_k, sizeof(fft_host_in), GpuAllocFlags::kVram).value();
        const auto vram_t1 = hal.alloc_buffer(ctx_k, sizeof(fft_host_in), GpuAllocFlags::kVram).value();
        const auto vram_t2 = hal.alloc_buffer(ctx_k, sizeof(fft_host_in), GpuAllocFlags::kVram).value();
        st.check(shm_in.is_ok() && shm_out.is_ok(), "nv_comp.gate2_import_pinned_host_shm_ok");

        GpuProgramCreateDesc fft_pdesc{};
        fft_pdesc.format = ComputeProgramFormat::NativeIsa;
        fft_pdesc.builtin = NativeKernelBuiltin::FftRadixStockham;
        const u64 prog_fft = hal.create_program(ctx_k, fft_pdesc).value();
        // Use > 32-bit sequence numbers (`> 2^34`) to verify zero upper-dword truncation in 64-bit semaphores!
        constexpr u64 kSeq1 = 0x0000000500000001ULL;
        constexpr u64 kSeq2 = 0x0000000500000002ULL;
        const auto fence = hal.create_fence(ctx_k, 0x0000000500000000ULL).value();

        // Single pipelined batch across Async Copy Engine + Compute Queue synchronized solely via 64-bit TimelineFence!
        StaticArray<GpuComputeCmd, 8> fft_cmds{};
        // 1) Transfer Queue: DMA copy Shm -> VRAM t0, signal fence = kSeq1
        fft_cmds[0].kind = GpuCmdKind::CopyBuffer;
        fft_cmds[0].queue = GpuQueueKind::Transfer;
        fft_cmds[0].src_buffer_id = shm_in.value().buffer_id;
        fft_cmds[0].dst_buffer_id = vram_t0.buffer_id;
        fft_cmds[0].byte_count = sizeof(fft_host_in);
        fft_cmds[1].kind = GpuCmdKind::SignalFence;
        fft_cmds[1].queue = GpuQueueKind::Transfer;
        fft_cmds[1].fence_id = fence.fence_id;
        fft_cmds[1].fence_value = kSeq1;
        // 2) Compute Queue: GPU-wait fence >= kSeq1, run Forward FFT (t0 -> t1), run Inverse IFFT (t1 -> t2), signal fence = kSeq2
        fft_cmds[2].kind = GpuCmdKind::WaitFence;
        fft_cmds[2].queue = GpuQueueKind::Compute;
        fft_cmds[2].fence_id = fence.fence_id;
        fft_cmds[2].fence_value = kSeq1;

        fft_cmds[3].kind = GpuCmdKind::Dispatch;
        fft_cmds[3].queue = GpuQueueKind::Compute;
        fft_cmds[3].program_id = prog_fft;
        fft_cmds[3].bindings[0] = vram_t0.buffer_id;
        fft_cmds[3].bindings[1] = vram_t1.buffer_id;
        fft_cmds[3].binding_count = 2u;
        const u32 fwd_push[3]{kFftN, 1u, 0u};
        mem_copy(fft_cmds[3].push_constants, fwd_push, sizeof(fwd_push));
        fft_cmds[3].push_const_bytes = sizeof(fwd_push);

        fft_cmds[4].kind = GpuCmdKind::Dispatch;
        fft_cmds[4].queue = GpuQueueKind::Compute;
        fft_cmds[4].program_id = prog_fft;
        fft_cmds[4].bindings[0] = vram_t1.buffer_id;
        fft_cmds[4].bindings[1] = vram_t2.buffer_id;
        fft_cmds[4].binding_count = 2u;
        const u32 inv_push[3]{kFftN, 1u, 1u};
        mem_copy(fft_cmds[4].push_constants, inv_push, sizeof(inv_push));
        fft_cmds[4].push_const_bytes = sizeof(inv_push);

        fft_cmds[5].kind = GpuCmdKind::SignalFence;
        fft_cmds[5].queue = GpuQueueKind::Compute;
        fft_cmds[5].fence_id = fence.fence_id;
        fft_cmds[5].fence_value = kSeq2;
        // 3) Transfer Queue: GPU-wait fence >= kSeq2, DMA copy VRAM t2 -> Shm out
        fft_cmds[6].kind = GpuCmdKind::WaitFence;
        fft_cmds[6].queue = GpuQueueKind::Transfer;
        fft_cmds[6].fence_id = fence.fence_id;
        fft_cmds[6].fence_value = kSeq2;
        fft_cmds[7].kind = GpuCmdKind::CopyBuffer;
        fft_cmds[7].queue = GpuQueueKind::Transfer;
        fft_cmds[7].src_buffer_id = vram_t2.buffer_id;
        fft_cmds[7].dst_buffer_id = shm_out.value().buffer_id;
        fft_cmds[7].byte_count = sizeof(fft_host_out);

        const u32 kicks_before = cbar0.doorbells;
        st.check(hal.submit_batch(ctx_k, fft_cmds.as_ref()).is_ok(), "nv_comp.gate2_3_submit_dma_fft_ifft_batch_ok");
        st.check(cbar0.doorbells == kicks_before + 2u &&
                 hal.wait_fence(ctx_k, fence.fence_id, kSeq2).is_ok() &&
                 *fence.cpu_seq_ptr == kSeq2,
                 "nv_comp.gate2_dual_queue_doorbells_and_full_64bit_timeline_fence_ok");

        // Verify Dynamic QMD Slab Growth when a single batch exceeds 64 Dispatches (`80 > 64`)!
        st.check(nv_comp.debug_context_qmd_slab_count(ctx_k) == 1u, "nv_comp.qmd_initial_1_slab");
        Array<GpuComputeCmd> big_batch{};
        big_batch.resize(80u, fft_cmds[3]);
        st.check(hal.submit_batch(ctx_k, big_batch.as_ref()).is_ok() &&
                 nv_comp.debug_context_qmd_slab_count(ctx_k) == 2u,
                 "nv_comp.qmd_slab_autogrew_for_80_dispatch_batch");

        f64 fft_max_err = 0.0;
        for (u32 i = 0u; i < kFftN * 2u; ++i) {
            const f64 err = keel::abs(as<f64>(fft_host_out[i]) - as<f64>(fft_host_in[i]));
            if (err > fft_max_err) fft_max_err = err;
        }
        st.check(fft_max_err < 1e-5, "nv_comp.gate3_complex64_fft_ifft_roundtrip_accuracy");

        // GATE 4 & 5: Scientific IEEE-754 `FP64 DGEMM` (`[8x8]`) & Quantized AI `Q8 dp4a GEMV`
        {
            StaticArray<f64, 64> da{};
            StaticArray<f64, 64> db{};
            StaticArray<f64, 64> dc{};
            for (u32 i = 0u; i < 64u; ++i) {
                da[i] = as<f64>(i + 1u) * 0.125;
                db[i] = (i % 9u == 0u) ? 2.0 : -0.5;
            }
            const auto ba = hal.import_host_memory(ctx_k, 0x10010000ULL, da.data(), sizeof(da)).value();
            const auto bb = hal.import_host_memory(ctx_k, 0x10012000ULL, db.data(), sizeof(db)).value();
            const auto bc = hal.import_host_memory(ctx_k, 0x10014000ULL, dc.data(), sizeof(dc)).value();

            GpuProgramCreateDesc dpdesc{};
            dpdesc.format = ComputeProgramFormat::NativeIsa;
            dpdesc.builtin = NativeKernelBuiltin::DgemmTiled;
            const u64 prog_dgemm = hal.create_program(ctx_k, dpdesc).value();

            GpuComputeCmd dcmd{};
            dcmd.kind = GpuCmdKind::Dispatch;
            dcmd.program_id = prog_dgemm;
            dcmd.bindings[0] = ba.buffer_id;
            dcmd.bindings[1] = bb.buffer_id;
            dcmd.bindings[2] = bc.buffer_id;
            dcmd.binding_count = 3u;
            const u32 ddims[3]{8u, 8u, 8u};
            mem_copy(dcmd.push_constants, ddims, sizeof(ddims));
            dcmd.push_const_bytes = sizeof(ddims);
            st.check(hal.submit_batch(ctx_k, ArrayRef<GpuComputeCmd>(&dcmd, 1u)).is_ok(), "nv_comp.gate4_dgemm_fp64_submit");

            f64 dgemm_err = 0.0;
            for (u32 r = 0u; r < 8u; ++r) {
                for (u32 c = 0u; c < 8u; ++c) {
                    f64 ref = 0.0;
                    for (u32 p = 0u; p < 8u; ++p) ref += da[r * 8u + p] * db[p * 8u + c];
                    const f64 df = keel::abs(dc[r * 8u + c] - ref);
                    if (df > dgemm_err) dgemm_err = df;
                }
            }
            st.check(dgemm_err < 1e-12, "nv_comp.gate4_dgemm_fp64_ieee_exact");

            // Gate 5: Quantized INT8 `dp4a` GEMV (`4 rows x 16 int8 cols`)
            StaticArray<i8, 64> w_i8{};
            StaticArray<i8, 16> x_i8{};
            StaticArray<i32, 4> y_i32{};
            for (u32 i = 0u; i < 64u; ++i) w_i8[i] = as<i8>((as<i32>(i) % 11) - 5);
            for (u32 i = 0u; i < 16u; ++i) x_i8[i] = as<i8>(as<i32>(i) - 7);
            const auto bw = hal.import_host_memory(ctx_k, 0x10020000ULL, w_i8.data(), sizeof(w_i8)).value();
            const auto bx = hal.import_host_memory(ctx_k, 0x10021000ULL, x_i8.data(), sizeof(x_i8)).value();
            const auto by = hal.import_host_memory(ctx_k, 0x10022000ULL, y_i32.data(), sizeof(y_i32)).value();

            GpuProgramCreateDesc qpdesc{};
            qpdesc.format = ComputeProgramFormat::NativeIsa;
            qpdesc.builtin = NativeKernelBuiltin::Q8GemvDp4a;
            const u64 prog_q8 = hal.create_program(ctx_k, qpdesc).value();

            GpuComputeCmd qcmd{};
            qcmd.kind = GpuCmdKind::Dispatch;
            qcmd.program_id = prog_q8;
            qcmd.bindings[0] = bw.buffer_id;
            qcmd.bindings[1] = bx.buffer_id;
            qcmd.bindings[2] = by.buffer_id;
            qcmd.binding_count = 3u;
            const u32 qdims[2]{4u, 4u}; // 4 rows, 4 packed u32 (= 16 int8)
            mem_copy(qcmd.push_constants, qdims, sizeof(qdims));
            qcmd.push_const_bytes = sizeof(qdims);
            st.check(hal.submit_batch(ctx_k, ArrayRef<GpuComputeCmd>(&qcmd, 1u)).is_ok(), "nv_comp.gate5_q8_dp4a_submit");

            bool q8_exact = true;
            for (u32 r = 0u; r < 4u; ++r) {
                i32 ref = 0;
                for (u32 c = 0u; c < 16u; ++c) ref += as<i32>(w_i8[r * 16u + c]) * as<i32>(x_i8[c]);
                if (y_i32[r] != ref) q8_exact = false;
            }
            st.check(q8_exact, "nv_comp.gate5_q8_dp4a_gemv_exact");
        }

        // GATE 6 & 7: Multi-Process Isolation, Zero-Copy Cross-Process VRAM Share, & Isolated Per-Context TDR
        {
            GpuContextCreateDesc cdesc_b{};
            cdesc_b.owner_pid = 202u; // Process B sharing the exact same RTX 5080!
            cdesc_b.priority = GpuContextPriority::Interactive;
            const u64 ctx_b = hal.create_context(cdesc_b).value();

            // Process A allocates a VRAM buffer, fills it via DMA FillBuffer (`0x40000000` = 2.0f), and exports token
            const auto shared_a = hal.alloc_buffer(ctx_a, 4096u, GpuAllocFlags::kVram).value();
            // Verify Process B CANNOT translate or see Process A's private `gpu_va` before explicit import!
            const auto tr_a_in_a = nv_comp.debug_translate_va(ctx_a, shared_a.gpu_va);
            const auto tr_a_in_b_before = nv_comp.debug_translate_va(ctx_b, shared_a.gpu_va);
            st.check(tr_a_in_a.has_value() && !tr_a_in_b_before.has_value(),
                     "nv_comp.gate6_per_process_49bit_mmu_isolated");

            GpuComputeCmd fill_cmd{};
            fill_cmd.kind = GpuCmdKind::FillBuffer;
            fill_cmd.queue = GpuQueueKind::Transfer;
            fill_cmd.dst_buffer_id = shared_a.buffer_id;
            fill_cmd.byte_count = 64u;
            fill_cmd.fill_pattern_u32 = keel::bit_cast<u32>(3.5f);
            st.check(hal.submit_batch(ctx_a, ArrayRef<GpuComputeCmd>(&fill_cmd, 1u)).is_ok(),
                     "nv_comp.gate6_ctx_a_fill_vram_ok");

            const auto tok = hal.export_buffer(ctx_a, shared_a.buffer_id);
            st.check(tok.is_ok() && tok.value().size_bytes == 4096u, "nv_comp.gate6_ctx_a_export_token_ok");

            // Process B imports the token directly into Process B's own 49-bit `PDB` (same physical VRAM, zero RAM copy!)
            const auto shared_in_b = hal.import_shared_buffer(ctx_b, tok.value());
            st.check(shared_in_b.is_ok(), "nv_comp.gate6_ctx_b_import_shared_vram_ok");
            const auto tr_b = nv_comp.debug_translate_va(ctx_b, shared_in_b.value().gpu_va);
            st.check(tr_b.has_value() && tr_b.value().phys_addr == tr_a_in_a.value().phys_addr,
                     "nv_comp.gate6_zero_copy_same_vram_phys_in_two_pdbs");

            // Gate 7: Simulate Process A hanging and trigger Per-Context TDR reset on Process A ONLY!
            st.check(hal.reset_context_tdr(ctx_a).is_ok(), "nv_comp.gate7_per_context_tdr_reset_ctx_a");
            const auto st_a = hal.query_context_stats(ctx_a).value();
            const auto st_b = hal.query_context_stats(ctx_b).value();
            st.check(st_a.context_lost && st_a.tdr_resets == 1u && !st_b.context_lost && st_b.tdr_resets == 0u,
                     "nv_comp.gate7_ctx_a_isolated_ctx_b_unharmed");
            // Further submissions on lost ctx_a are rejected, while ctx_b still reads the shared VRAM data cleanly!
            st.check(!hal.submit_batch(ctx_a, ArrayRef<GpuComputeCmd>(&fill_cmd, 1u)).is_ok(),
                     "nv_comp.gate7_lost_ctx_a_rejects_submit");

            StaticArray<f32, 16> readback_b{};
            const auto out_b = hal.import_host_memory(ctx_b, 0x10030000ULL, readback_b.data(), sizeof(readback_b)).value();
            GpuComputeCmd copy_b{};
            copy_b.kind = GpuCmdKind::CopyBuffer;
            copy_b.queue = GpuQueueKind::Transfer;
            copy_b.src_buffer_id = shared_in_b.value().buffer_id;
            copy_b.dst_buffer_id = out_b.buffer_id;
            copy_b.byte_count = sizeof(readback_b);
            st.check(hal.submit_batch(ctx_b, ArrayRef<GpuComputeCmd>(&copy_b, 1u)).is_ok() &&
                     readback_b[0] == 3.5f && readback_b[15] == 3.5f,
                     "nv_comp.gate7_ctx_b_continues_and_preserves_vram_after_ctx_a_tdr");

            keel::discard(hal.release_export_token(tok.value().export_token));
            st.check(hal.destroy_context(ctx_a).is_ok() && hal.destroy_context(ctx_b).is_ok(),
                     "nv_comp.gate7_contexts_destroyed_cleanly");
        }

        st.check(hal.destroy_context(ctx_k).is_ok(), "nv_comp.kernel_ctx_destroyed_cleanly");
        global_gpu_compute_registry().clear();
        nv_comp.shutdown();
    }

    keel::println("cmdeck test_drivers_host: passed={} failed={}", st.passed, st.failed);
    return (st.failed == 0u) ? 0 : 1;
}
