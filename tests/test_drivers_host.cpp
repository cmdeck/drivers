#include "cmdeck/drivers/nic_drivers.h"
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

    keel::println("cmdeck test_drivers_host: passed={} failed={}", st.passed, st.failed);
    return (st.failed == 0u) ? 0 : 1;
}
