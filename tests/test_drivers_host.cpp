#include "cmdeck/drivers/nic_drivers.h"
#include "cmdeck/drivers/ps2_kbd.h"
#include "cmdeck/drivers/usb.h"
#include "cmdeck/drivers/usb_msc.h"
#include "keel/core.h"
#include "keel/format.h"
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
        csw_bytes[12] = 1u; // CHECK CONDITION
        MscCsw out{};
        st.check(try_decode_early_msc_csw(ByteRef(csw_bytes, 13u), 99u, out), "msc.early_csw_detected");
        st.check(out.tag == 99u && out.status == 1u, "msc.early_csw_fields");
        st.check(!try_decode_early_msc_csw(ByteRef(csw_bytes, 13u), 100u, out), "msc.early_csw_wrong_tag");
    }

    // 3. SuperSpeed USB descriptor parser with Companion descriptor (0x30).
    {
        const u8 cfg[] = {
            9u, 0x02u, 38u, 0u, 1u, 1u, 0u, 0x80u, 50u,      // Config
            9u, 0x04u, 0u, 0u, 2u, 0x08u, 0x06u, 0x50u, 0u,  // MSC BOT interface
            7u, 0x05u, 0x81u, 0x02u, 0x00u, 0x04u, 0u,       // Bulk IN MPS=1024
            6u, 0x30u, 0x07u, 0x00u, 0x00u, 0x00u,           // SS Companion burst=7
            7u, 0x05u, 0x02u, 0x02u, 0x00u, 0x04u, 0u,       // Bulk OUT MPS=1024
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

    // 5. Realtek PCI ID classification (RTL8168H).
    {
        st.check(is_realtek_r8169_pci_id(0x10ECu, 0x8168u), "nic.rtl8168_classified");
    }

    keel::println("cmdeck test_drivers_host: passed={} failed={}", st.passed, st.failed);
    return (st.failed == 0u) ? 0 : 1;
}
