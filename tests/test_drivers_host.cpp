#include "cmdeck/drivers/hda_codec.h"
#include "cmdeck/drivers/nic_drivers.h"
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

    keel::println("cmdeck test_drivers_host: passed={} failed={}", st.passed, st.failed);
    return (st.failed == 0u) ? 0 : 1;
}
