#include "cmdeck/drivers/usb_msc.h"
#include "cmdeck/kernel/irq.h"
#include "keel/format.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

namespace {

void write_le32(u8* p, u32 v) noexcept {
    p[0] = as<u8>(v & 0xFFu);
    p[1] = as<u8>((v >> 8) & 0xFFu);
    p[2] = as<u8>((v >> 16) & 0xFFu);
    p[3] = as<u8>((v >> 24) & 0xFFu);
}

[[nodiscard]] u32 read_le32(const u8* p) noexcept {
    return as<u32>(p[0]) |
           (as<u32>(p[1]) << 8) |
           (as<u32>(p[2]) << 16) |
           (as<u32>(p[3]) << 24);
}

[[nodiscard]] u32 read_be32(const u8* p) noexcept {
    return (as<u32>(p[0]) << 24) |
           (as<u32>(p[1]) << 16) |
           (as<u32>(p[2]) << 8) |
           as<u32>(p[3]);
}

[[nodiscard]] u64 read_be64(const u8* p) noexcept {
    return (as<u64>(read_be32(p)) << 32) | as<u64>(read_be32(p + 4u));
}

void write_be16(u8* p, u16 v) noexcept {
    p[0] = as<u8>((v >> 8) & 0xFFu);
    p[1] = as<u8>(v & 0xFFu);
}

void write_be32(u8* p, u32 v) noexcept {
    p[0] = as<u8>((v >> 24) & 0xFFu);
    p[1] = as<u8>((v >> 16) & 0xFFu);
    p[2] = as<u8>((v >> 8) & 0xFFu);
    p[3] = as<u8>(v & 0xFFu);
}

void write_be64(u8* p, u64 v) noexcept {
    write_be32(p + 0u, as<u32>(v >> 32));
    write_be32(p + 4u, as<u32>(v & 0xFFFFFFFFULL));
}

[[nodiscard]] const UsbInterfaceAltInfo* find_best_msc_bot_alt(const UsbParsedConfig& cfg) noexcept {
    // Prefer SCSI Transparent (0x06), then SFF-8070i (0x05), ATAPI (0x02), generic (0x00).
    // Strictly skip UASP (protocol 0x62), which requires USB 3.0 Streams.
    const u8 preferred_subs[4] = {0x06u, 0x05u, 0x02u, 0x00u};
    for (usize s = 0u; s < 4u; ++s) {
        if (const UsbInterfaceAltInfo* alt = cfg.find_class_alt(0x08u, u8{preferred_subs[s]}, u8{0x50u})) {
            if (alt->find_endpoint(UsbEndpointType::Bulk, true) &&
                alt->find_endpoint(UsbEndpointType::Bulk, false)) {
                return alt;
            }
        }
    }
    for (usize i = 0u; i < cfg.alt_count; ++i) {
        const UsbInterfaceAltInfo& alt = cfg.alts[i];
        if (alt.class_code == 0x08u && alt.protocol == 0x50u &&
            alt.find_endpoint(UsbEndpointType::Bulk, true) &&
            alt.find_endpoint(UsbEndpointType::Bulk, false)) {
            return &alt;
        }
    }
    return nullptr;
}

} // namespace

void encode_scsi_rw10_cdb(bool is_write, u32 lba, u16 blocks, u8 out10[10]) noexcept {
    mem_zero(out10, 10u);
    out10[0] = is_write ? 0x2Au : 0x28u;
    write_be32(out10 + 2u, lba);
    write_be16(out10 + 7u, blocks);
}

void encode_scsi_rw16_cdb(bool is_write, u64 lba, u32 blocks, u8 out16[16]) noexcept {
    mem_zero(out16, 16u);
    out16[0] = is_write ? 0x8Au : 0x88u;
    write_be64(out16 + 2u, lba);
    write_be32(out16 + 10u, blocks);
}

Error encode_msc_cbw(u32 tag,
                     u32 data_len,
                     bool dir_in,
                     u8 lun,
                     ByteRef cdb,
                     MutByteRef out31) noexcept {
    if (out31.size() < 31u || !out31.data() || cdb.empty() || cdb.size() > 16u || !cdb.data()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    mem_zero(out31.data(), 31u);
    write_le32(out31.data() + 0u, kMscCbwSignature);
    write_le32(out31.data() + 4u, tag);
    write_le32(out31.data() + 8u, data_len);
    // USB MSC BOT §5.1: bmCBWFlags bit 7 MUST be 0 when dCBWDataTransferLength == 0.
    const bool cbw_dir_in = (data_len > 0u) && dir_in;
    out31[12] = cbw_dir_in ? 0x80u : 0x00u;
    out31[13] = lun & 0x0Fu;
    out31[14] = as<u8>(cdb.size());
    mem_copy(out31.data() + 15u, cdb.data(), cdb.size());
    return Error::ok();
}

Error decode_msc_csw(ByteRef in13, u32 expected_tag, MscCsw& out) noexcept {
    if (in13.size() < 13u || !in13.data()) {
        return Error{ErrorCode::InvalidData, 0};
    }
    const u32 sig = read_le32(in13.data() + 0u);
    const u32 tag = read_le32(in13.data() + 4u);
    if (sig != kMscCswSignature || tag != expected_tag) {
        return Error{ErrorCode::InvalidData, 0};
    }
    out.tag = tag;
    out.data_residue = read_le32(in13.data() + 8u);
    out.status = in13[12];
    return Error::ok();
}

bool try_decode_early_msc_csw(ByteRef in_bytes, u32 expected_tag, MscCsw& out) noexcept {
    if (in_bytes.size() != 13u || !in_bytes.data()) {
        return false;
    }
    return decode_msc_csw(in_bytes, expected_tag, out).is_ok();
}

#if defined(KEEL_FREESTANDING)

void UsbMscDevice::recover_endpoint_stall(u8 ep_addr) noexcept {
    if (!m_bus || !m_xhci) return;
    keel::discard(m_bus->clear_endpoint_halt(m_slot_id, ep_addr));
    keel::discard(m_xhci->reset_halted_endpoint(m_slot_id, ep_addr));
}

void UsbMscDevice::bulk_only_reset() noexcept {
    if (!m_bus || !m_xhci) return;
    const UsbSetupPacket req{
        0x21u, // Host-to-device, Class, Interface
        0xFFu, // Bulk-Only Mass Storage Reset
        0u,
        as<u16>(m_iface_num),
        0u,
    };
    keel::discard(m_xhci->control_transfer(m_slot_id, req, {}, {}, 1000u));
    sleep_us(20000u);
    recover_endpoint_stall(m_ep_in);
    recover_endpoint_stall(m_ep_out);
}

void UsbMscDevice::request_sense_clear() noexcept {
    const u8 sense_cdb[6] = {0x03u, 0u, 0u, 0u, 18u, 0u};
    u8 sense[18]{};
    MscCsw scsw{};
    keel::discard(scsi_command(ByteRef(sense_cdb, sizeof(sense_cdb)), true, MutByteRef(sense, sizeof(sense)), {}, scsw));
}

Error UsbMscDevice::scsi_command(ByteRef cdb,
                                 bool dir_in,
                                 MutByteRef data_in,
                                 ByteRef data_out,
                                 MscCsw& out_csw) noexcept {
    if (!m_xhci) return Error{ErrorCode::InvalidArgument, 0};
    const u32 tag = m_next_tag++;
    if (m_next_tag == 0u) m_next_tag = 1u;

    const u32 data_len = dir_in ? as<u32>(data_in.size()) : as<u32>(data_out.size());
    u8 cbw[31]{};
    const Error enc_err = encode_msc_cbw(tag, data_len, dir_in, m_lun, cdb, MutByteRef(cbw, sizeof(cbw)));
    if (enc_err.is_err()) return enc_err;

    auto w_cbw = m_xhci->bulk_transfer(m_slot_id, m_ep_out, {}, ByteRef(cbw, sizeof(cbw)), 2000u);
    if (w_cbw.is_err()) {
        if (w_cbw.error().os_error == as<i32>(kXhciCcStall)) {
            recover_endpoint_stall(m_ep_out);
        } else {
            bulk_only_reset();
        }
        return w_cbw.error();
    }

    if (data_len > 0u) {
        auto dr = dir_in
                      ? m_xhci->bulk_transfer(m_slot_id, m_ep_in, data_in, {}, 5000u)
                      : m_xhci->bulk_transfer(m_slot_id, m_ep_out, {}, data_out, 5000u);
        if (dr.is_err()) {
            if (dr.error().os_error == as<i32>(kXhciCcStall)) {
                recover_endpoint_stall(dir_in ? m_ep_in : m_ep_out);
            } else {
                bulk_only_reset();
                return dr.error();
            }
        } else if (dir_in && data_len >= 13u &&
                   try_decode_early_msc_csw(ByteRef(data_in.data(), dr.value()), tag, out_csw)) {
            // Some SuperSpeed USB flash controllers (e.g. Transcend JetFlash / SMI) abort Data-IN
            // and return the 13-byte CSW directly on the Data-IN short packet.
            return Error::ok();
        }
    }

    u8 csw_raw[13]{};
    auto r_csw = m_xhci->bulk_transfer(m_slot_id, m_ep_in, MutByteRef(csw_raw, sizeof(csw_raw)), {}, 2000u);
    if (r_csw.is_err()) {
        if (r_csw.error().os_error == as<i32>(kXhciCcStall)) {
            recover_endpoint_stall(m_ep_in);
            r_csw = m_xhci->bulk_transfer(m_slot_id, m_ep_in, MutByteRef(csw_raw, sizeof(csw_raw)), {}, 2000u);
        }
        if (r_csw.is_err()) {
            bulk_only_reset();
            return r_csw.error();
        }
    }
    const Error dec_err = decode_msc_csw(ByteRef(csw_raw, r_csw.value()), tag, out_csw);
    if (dec_err.is_err() || out_csw.status == 2u) {
        bulk_only_reset();
        return dec_err.is_err() ? dec_err : Error{ErrorCode::IoError, 2};
    }
    return Error::ok();
}

Error UsbMscDevice::init(UsbBus& bus, const UsbDeviceRecord& dev) noexcept {
    LockGuard<Mutex> lk(m_io_mu);
    shutdown_locked();
    XhciController* xhci = bus.controller();
    if (!xhci) return Error{ErrorCode::InvalidArgument, 0};

    const UsbInterfaceAltInfo* msc = find_best_msc_bot_alt(dev.active_config);
    if (!msc) {
        if (dev.dev_desc.dev_class == 0x08u || dev.active_config.find_class_alt(0x08u) != nullptr) {
            keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} no BOT (0x50) bulk interface found",
                          dev.slot_id, dev.dev_desc.vendor_id, dev.dev_desc.product_id);
        }
        return Error{ErrorCode::NotFound, 0};
    }
    const UsbEndpointInfo* ep_in = msc->find_endpoint(UsbEndpointType::Bulk, true);
    const UsbEndpointInfo* ep_out = msc->find_endpoint(UsbEndpointType::Bulk, false);
    if (!ep_in || !ep_out) {
        return Error{ErrorCode::NotFound, 0};
    }

    if (msc->alt_setting != 0u) {
        const Error se = bus.set_interface(dev.slot_id, msc->iface_num, msc->alt_setting);
        if (se.is_err()) {
            keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} SET_INTERFACE alt={} failed code={}",
                          dev.slot_id, dev.dev_desc.vendor_id, dev.dev_desc.product_id,
                          msc->alt_setting, as<i32>(se.code));
            return se;
        }
    }

    const XhciEndpointConfig eps[2] = {
        {ep_in->addr, UsbEndpointType::Bulk, ep_in->max_packet_size, 0u, ep_in->max_burst, 0u, 0u},
        {ep_out->addr, UsbEndpointType::Bulk, ep_out->max_packet_size, 0u, ep_out->max_burst, 0u, 0u},
    };
    const Error cfg_err = xhci->configure_endpoints(dev.slot_id, ArrayRef<XhciEndpointConfig>(eps, 2u));
    if (cfg_err.is_err()) {
        keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} configure_endpoints failed code={} os={}",
                      dev.slot_id, dev.dev_desc.vendor_id, dev.dev_desc.product_id,
                      as<i32>(cfg_err.code), cfg_err.os_error);
        return cfg_err;
    }

    m_bus = &bus;
    m_xhci = xhci;
    m_slot_id = dev.slot_id;
    m_iface_num = msc->iface_num;
    m_ep_in = ep_in->addr;
    m_ep_out = ep_out->addr;
    m_lun = 0u;

    // Optional GET_MAX_LUN (BOT §3.2): STALL is legal on single-LUN flash drives.
    {
        u8 max_lun = 0u;
        const UsbSetupPacket get_lun{0xA1u, 0xFEu, 0u, as<u16>(m_iface_num), 1u};
        const auto lr = xhci->control_transfer(m_slot_id, get_lun, MutByteRef(&max_lun, 1u), {}, 500u);
        if (lr.is_err() && lr.error().os_error == as<i32>(kXhciCcStall)) {
            keel::discard(bus.clear_endpoint_halt(m_slot_id, 0u));
        }
    }

    // 1. SCSI INQUIRY (0x12) with retry + REQUEST SENSE on CHECK CONDITION.
    bool inq_ok = false;
    Error last_err = Error::ok();
    u8 last_csw = 0u;
    for (u32 attempt = 0u; attempt < 3u; ++attempt) {
        const u8 cdb[6] = {0x12u, 0u, 0u, 0u, 36u, 0u};
        u8 inq[36]{};
        MscCsw csw{};
        last_err = scsi_command(ByteRef(cdb, sizeof(cdb)), true, MutByteRef(inq, sizeof(inq)), {}, csw);
        last_csw = csw.status;
        if (last_err.is_ok() && csw.status == 0u) {
            inq_ok = true;
            break;
        }
        if (csw.status == 1u) request_sense_clear();
        sleep_us(20000u);
    }
    if (!inq_ok) {
        keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} INQUIRY failed code={} os={} csw={}",
                      dev.slot_id, dev.dev_desc.vendor_id, dev.dev_desc.product_id,
                      as<i32>(last_err.code), last_err.os_error, last_csw);
        shutdown_locked();
        return last_err.is_err() ? last_err : Error{ErrorCode::IoError, as<i32>(last_csw)};
    }

    // 2. SCSI TEST UNIT READY (0x00) + REQUEST SENSE retry loop (up to 1.5s for real NAND FTL init).
    for (u32 attempt = 0u; attempt < 50u; ++attempt) {
        const u8 tur[6] = {0x00u, 0u, 0u, 0u, 0u, 0u};
        MscCsw csw{};
        if (scsi_command(ByteRef(tur, sizeof(tur)), false, {}, {}, csw).is_ok() && csw.status == 0u) {
            break;
        }
        request_sense_clear();
        sleep_us(30000u);
    }

    // 3. SCSI READ CAPACITY(10) (0x25) with retries + READ CAPACITY(16) fallback.
    u8 cap10[8]{};
    const u8 rc10[10] = {0x25u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    bool cap_ok = false;
    for (u32 attempt = 0u; attempt < 5u; ++attempt) {
        MscCsw csw{};
        last_err = scsi_command(ByteRef(rc10, sizeof(rc10)), true, MutByteRef(cap10, sizeof(cap10)), {}, csw);
        last_csw = csw.status;
        if (last_err.is_ok() && csw.status == 0u) {
            cap_ok = true;
            break;
        }
        request_sense_clear();
        sleep_us(20000u);
    }
    if (!cap_ok) {
        keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} READ_CAPACITY(10) failed code={} os={} csw={}",
                      dev.slot_id, dev.dev_desc.vendor_id, dev.dev_desc.product_id,
                      as<i32>(last_err.code), last_err.os_error, last_csw);
        shutdown_locked();
        return last_err.is_err() ? last_err : Error{ErrorCode::IoError, as<i32>(last_csw)};
    }

    const u32 last_lba32 = read_be32(cap10 + 0u);
    m_block_size = read_be32(cap10 + 4u);
    if (last_lba32 == Limits<u32>::kMax) {
        u8 rc16[16]{};
        rc16[0] = 0x9Eu;
        rc16[1] = 0x10u;
        write_be32(rc16 + 10u, 32u);
        u8 cap16[32]{};
        MscCsw csw16{};
        const Error e16 = scsi_command(ByteRef(rc16, sizeof(rc16)), true, MutByteRef(cap16, sizeof(cap16)), {}, csw16);
        if (e16.is_err() || csw16.status != 0u) {
            keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} READ_CAPACITY(16) failed code={} csw={}",
                          dev.slot_id, dev.dev_desc.vendor_id, dev.dev_desc.product_id,
                          as<i32>(e16.code), csw16.status);
            shutdown_locked();
            return e16.is_err() ? e16 : Error{ErrorCode::IoError, as<i32>(csw16.status)};
        }
        m_block_count = read_be64(cap16 + 0u) + 1u;
        m_block_size = read_be32(cap16 + 8u);
    } else {
        m_block_count = as<u64>(last_lba32) + 1u;
    }

    if (m_block_size == 0u || m_block_count == 0u) {
        keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} invalid geometry blocks={} bs={}",
                      dev.slot_id, dev.dev_desc.vendor_id, dev.dev_desc.product_id,
                      m_block_count, m_block_size);
        shutdown_locked();
        return Error{ErrorCode::InvalidData, 0};
    }
    m_initialized = true;
    keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} iface={} alt={} epIn=0x{:02x} epOut=0x{:02x} mps={} burst={} blocks={} bs={} OK",
                  dev.slot_id, dev.dev_desc.vendor_id, dev.dev_desc.product_id,
                  m_iface_num, msc->alt_setting, m_ep_in, m_ep_out,
                  ep_in->max_packet_size, ep_in->max_burst,
                  m_block_count, m_block_size);
    return Error::ok();
}

void UsbMscDevice::shutdown_locked() noexcept {
    m_bus = nullptr;
    m_xhci = nullptr;
    m_slot_id = 0u;
    m_iface_num = 0u;
    m_ep_in = 0u;
    m_ep_out = 0u;
    m_block_size = 0u;
    m_block_count = 0u;
    m_initialized = false;
}

void UsbMscDevice::shutdown() noexcept {
    LockGuard<Mutex> lk(m_io_mu);
    shutdown_locked();
}

Error UsbMscDevice::read_blocks(u64 lba, MutByteRef dst) noexcept {
    LockGuard<Mutex> lk(m_io_mu);
    if (!m_initialized || dst.empty() || (dst.size() % as<usize>(m_block_size)) != 0u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const u64 blocks = as<u64>(dst.size() / as<usize>(m_block_size));
    if (lba >= m_block_count || blocks > m_block_count - lba) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    usize off = 0u;
    u64 cur_lba = lba;
    u64 rem_blocks = blocks;
    while (rem_blocks > 0u) {
        const u16 chunk = (rem_blocks > 32u) ? 32u : as<u16>(rem_blocks);
        const usize chunk_bytes = as<usize>(chunk) * as<usize>(m_block_size);
        MscCsw csw{};
        Error e = Error::ok();
        if (cur_lba > as<u64>(Limits<u32>::kMax) ||
            as<u64>(chunk) > (0x100000000ULL - (cur_lba & 0xFFFFFFFFULL))) {
            u8 cdb16[16]{};
            encode_scsi_rw16_cdb(false, cur_lba, as<u32>(chunk), cdb16);
            e = scsi_command(ByteRef(cdb16, sizeof(cdb16)), true,
                             MutByteRef(dst.data() + off, chunk_bytes), {}, csw);
        } else {
            u8 cdb10[10]{};
            encode_scsi_rw10_cdb(false, as<u32>(cur_lba), chunk, cdb10);
            e = scsi_command(ByteRef(cdb10, sizeof(cdb10)), true,
                             MutByteRef(dst.data() + off, chunk_bytes), {}, csw);
        }
        if (e.is_err() || csw.status != 0u) {
            return e.is_err() ? e : Error{ErrorCode::IoError, as<i32>(csw.status)};
        }
        cur_lba += as<u64>(chunk);
        rem_blocks -= as<u64>(chunk);
        off += chunk_bytes;
    }
    return Error::ok();
}

Error UsbMscDevice::write_blocks(u64 lba, ByteRef src) noexcept {
    LockGuard<Mutex> lk(m_io_mu);
    if (!m_initialized || src.empty() || (src.size() % as<usize>(m_block_size)) != 0u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const u64 blocks = as<u64>(src.size() / as<usize>(m_block_size));
    if (lba >= m_block_count || blocks > m_block_count - lba) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    usize off = 0u;
    u64 cur_lba = lba;
    u64 rem_blocks = blocks;
    while (rem_blocks > 0u) {
        const u16 chunk = (rem_blocks > 32u) ? 32u : as<u16>(rem_blocks);
        const usize chunk_bytes = as<usize>(chunk) * as<usize>(m_block_size);
        MscCsw csw{};
        Error e = Error::ok();
        if (cur_lba > as<u64>(Limits<u32>::kMax) ||
            as<u64>(chunk) > (0x100000000ULL - (cur_lba & 0xFFFFFFFFULL))) {
            u8 cdb16[16]{};
            encode_scsi_rw16_cdb(true, cur_lba, as<u32>(chunk), cdb16);
            e = scsi_command(ByteRef(cdb16, sizeof(cdb16)), false,
                             {}, ByteRef(src.data() + off, chunk_bytes), csw);
        } else {
            u8 cdb10[10]{};
            encode_scsi_rw10_cdb(true, as<u32>(cur_lba), chunk, cdb10);
            e = scsi_command(ByteRef(cdb10, sizeof(cdb10)), false,
                             {}, ByteRef(src.data() + off, chunk_bytes), csw);
        }
        if (e.is_err() || csw.status != 0u) {
            return e.is_err() ? e : Error{ErrorCode::IoError, as<i32>(csw.status)};
        }
        cur_lba += as<u64>(chunk);
        rem_blocks -= as<u64>(chunk);
        off += chunk_bytes;
    }
    return Error::ok();
}

Error UsbMscDevice::flush() noexcept {
    LockGuard<Mutex> lk(m_io_mu);
    if (!m_initialized) return Error{ErrorCode::InvalidArgument, 0};
    u8 cdb[10]{};
    cdb[0] = 0x35u; // SYNCHRONIZE CACHE(10)
    MscCsw csw{};
    const Error e = scsi_command(ByteRef(cdb, sizeof(cdb)), false, {}, {}, csw);
    if (e.is_ok() && csw.status == 0u) {
        return Error::ok();
    }
    request_sense_clear();
    return Error::ok();
}

#endif // KEEL_FREESTANDING

} // namespace cmdeck
