#include "cmdeck/drivers/nvidia_compute.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

namespace {

// BAR0 GSP Falcon (`NV_PGSP` @ `0x110000`), RISC-V (`NV_PRISCV` @ `0x111000`), & WPR2 (`0x1FA824`)
constexpr usize kRegPgspMailbox0 = 0x110040u;
constexpr usize kRegPgspMailbox1 = 0x110044u;
constexpr usize kRegPgspCpuCtl = 0x110100u;     // bit 1 = STARTCPU, bit 4 = HALTED
constexpr usize kRegPgspQueueHead0 = 0x110C00u; // Command ring write doorbell
constexpr usize kRegPgspQueueTail1 = 0x110C80u; // Status ring read pointer
constexpr usize kRegPriscvBcrCtrl = 0x111188u;  // bit 0 = CORE_SELECT_RISCV (1)
constexpr usize kRegFbWpr2AddrLo = 0x1FA824u;
constexpr usize kRegFbWpr2AddrHi = 0x1FA828u;

// Heavy-Secure `NV_PSEC` (`SEC2` Falcon @ `BAR0 + 0x840000`) registers for PLM-protected WPR2 setup (`booter_load`)
constexpr usize kRegPsecMailbox0 = 0x840040u;
constexpr usize kRegPsecMailbox1 = 0x840044u;
constexpr usize kRegPsecCpuCtl = 0x840100u;      // bit 1 = STARTCPU, bit 4 = HALTED
constexpr usize kRegPsecBootVec = 0x840104u;
constexpr usize kRegPsecDmaTrfBase = 0x840110u;  // (dma_phys >> 8)
constexpr usize kRegPsecDmaTrfMOffs = 0x840114u; // Falcon IMEM/DMEM destination offset
constexpr usize kRegPsecDmaTrfCmd = 0x840118u;   // bit 1 = BUSY, bit 4 = IMEM, bit 2 = SECURE, [10:8] = 256B size
constexpr usize kRegPsecDmaTrfFOffs = 0x84011Cu; // Source byte offset inside DMA buffer
constexpr usize kRegPsecDmaTrfBase1 = 0x840128u; // Upper bits (dma_phys >> 40)
constexpr usize kRegPsecEngineReset = 0x840130u; // bit 0 = engine soft reset

constexpr usize kGspRingPages = 16u;       // 64 KiB ring (16 x 4 KiB pages)
constexpr usize kGspElemSize = 4096u;      // 4 KiB message slots (slots 1..15, slot 0 = shared header)
constexpr u32 kGspRingSlots = 15u;         // Usable message elements in 64 KiB ring
constexpr u64 kDefaultWpr2Carveout = 64ULL * 1024ULL * 1024ULL; // 64 MiB top-of-VRAM GSP heap carveout

struct GspFwWprMetaLayout {
    u64 magic;
    u64 revision;
    u64 sysmem_addr_of_radix3;
    u64 size_of_radix3_image;
    u64 sysmem_addr_of_cmd_ring;
    u64 sysmem_addr_of_stat_ring;
    u64 gsp_fw_wpr_start;
    u64 gsp_fw_wpr_end;
    u32 preserve_display_scanout;
    u32 chipset_code;
};

struct GspVrpcMsgHeader {
    u32 auth_tag_lo;
    u32 auth_tag_hi;
    u32 checksum;
    u32 seq_num;
    u32 elem_count;
    u32 rpc_magic;   // 'VRPC' (0x43505256)
    u32 function_id;
    u32 payload_bytes;
};

[[nodiscard]] u32 compute_vrpc_checksum(const u8* bytes, usize len) noexcept {
    u32 acc = 0u;
    usize off = 0u;
    while (off + 4u <= len) {
        u32 w = 0u;
        mem_copy(&w, bytes + off, sizeof(w));
        acc ^= w;
        off += 4u;
    }
    return acc;
}

[[nodiscard]] bool validate_gsp_firmware_header(ByteRef blob) noexcept {
    if (blob.size() < 64u) return false;
    const u8* p = blob.data();
    // 1) Standard RISC-V ELF64 GSP firmware image (`\x7FELF`, ELFCLASS64=2, EM_RISCV=243 @ offset 18)
    if (p[0] == 0x7Fu && p[1] == 'E' && p[2] == 'L' && p[3] == 'F') {
        if (p[4] != 2u) return false; // Must be 64-bit ELF
        u16 machine = 0u;
        mem_copy(&machine, p + 18u, sizeof(machine));
        return machine == 243u; // EM_RISCV
    }
    // 2) Packaged NVIDIA GSP binary container (`"NVGI"` or `"GSPF"` magic)
    if ((p[0] == 'N' && p[1] == 'V' && p[2] == 'G' && p[3] == 'I') ||
        (p[0] == 'G' && p[1] == 'S' && p[2] == 'P' && p[3] == 'F')) {
        return true;
    }
    return false;
}

[[nodiscard]] constexpr u32 timeslice_us_for_priority(GpuContextPriority prio) noexcept {
    switch (prio) {
        case GpuContextPriority::Realtime: return 4000u;
        case GpuContextPriority::Interactive: return 2500u;
        case GpuContextPriority::Normal: return 1200u;
        case GpuContextPriority::Background: return 500u;
    }
    return 1200u;
}

} // namespace

// ============================================================================
// NvidiaGspRadix3
// ============================================================================

Error NvidiaGspRadix3::build(PageBitmapAllocator& pages, ByteRef firmware_image) noexcept {
    reset();
    if (firmware_image.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize page_sz = PageBitmapAllocator::kPageSize; // 4096 B = 512 x u64 pointers
    const usize entries_per_page = page_sz / sizeof(u64); // 512
    const usize leaf_count = (firmware_image.size() + page_sz - 1u) / page_sz;
    const usize l2_count = (leaf_count + entries_per_page - 1u) / entries_per_page;
    const usize l1_count = (l2_count + entries_per_page - 1u) / entries_per_page;
    if (l1_count > entries_per_page) {
        return Error{ErrorCode::Overflow, 0}; // > 512 GiB impossible
    }

    auto rr = DmaBuffer::alloc(pages, 1u, 1u);
    if (!rr.is_ok()) return rr.error();
    m_root = keel::move(rr.value());
    mem_set(m_root.virt(), 0, page_sz);

    for (usize i = 0u; i < l1_count; ++i) {
        auto r = DmaBuffer::alloc(pages, 1u, 1u);
        if (!r.is_ok()) { reset(); return r.error(); }
        mem_set(r.value().virt(), 0, page_sz);
        reinterpret_cast<u64*>(m_root.virt())[i] = r.value().phys();
        m_l1_pages.push_back(keel::move(r.value()));
    }

    for (usize i = 0u; i < l2_count; ++i) {
        auto r = DmaBuffer::alloc(pages, 1u, 1u);
        if (!r.is_ok()) { reset(); return r.error(); }
        mem_set(r.value().virt(), 0, page_sz);
        const usize l1_idx = i / entries_per_page;
        const usize l1_off = i % entries_per_page;
        reinterpret_cast<u64*>(m_l1_pages[l1_idx].virt())[l1_off] = r.value().phys();
        m_l2_pages.push_back(keel::move(r.value()));
    }

    for (usize i = 0u; i < leaf_count; ++i) {
        auto r = DmaBuffer::alloc(pages, 1u, 1u);
        if (!r.is_ok()) { reset(); return r.error(); }
        mem_set(r.value().virt(), 0, page_sz);
        const usize src_off = i * page_sz;
        const usize copy_len = ((src_off + page_sz) <= firmware_image.size())
                                   ? page_sz
                                   : (firmware_image.size() - src_off);
        mem_copy(r.value().virt(), firmware_image.data() + src_off, copy_len);

        const usize l2_idx = i / entries_per_page;
        const usize l2_off = i % entries_per_page;
        reinterpret_cast<u64*>(m_l2_pages[l2_idx].virt())[l2_off] = r.value().phys();
        m_data_pages.push_back(keel::move(r.value()));
    }

    m_image_size = firmware_image.size();
    dma_wmb();
    return Error::ok();
}

void NvidiaGspRadix3::reset() noexcept {
    m_data_pages.clear();
    m_l2_pages.clear();
    m_l1_pages.clear();
    m_root.reset();
    m_image_size = 0u;
}

// ============================================================================
// NvidiaGspClient
// ============================================================================

Error NvidiaGspClient::execute_sec2_booter_load(PageBitmapAllocator& pages,
                                                GpuMmioIo& bar0,
                                                ByteRef booter_blob,
                                                u64 wpr_meta_phys,
                                                u64 wpr_start,
                                                u64 wpr_end) noexcept {
    if (booter_blob.size() < 256u || bar0.window_size() < 0x850000u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const usize dma_pages = (booter_blob.size() + PageBitmapAllocator::kPageSize - 1u) /
                            PageBitmapAllocator::kPageSize;
    auto ucode_dma = DmaBuffer::alloc(pages, dma_pages, 1u);
    if (!ucode_dma.is_ok()) return ucode_dma.error();
    mem_set(ucode_dma.value().virt(), 0, ucode_dma.value().size_bytes());
    mem_copy(ucode_dma.value().virt(), booter_blob.data(), booter_blob.size());
    dma_wmb();

    // 1. Soft-reset NV_PSEC (`SEC2` Falcon) and program DMA aperture base (`phys >> 8`)
    bar0.write32(kRegPsecEngineReset, 1u);
    bar0.udelay(10u);
    bar0.write32(kRegPsecEngineReset, 0u);

    const u64 dma_phys = ucode_dma.value().phys();
    bar0.write32(kRegPsecDmaTrfBase, as<u32>(dma_phys >> 8));
    bar0.write32(kRegPsecDmaTrfBase1, as<u32>(dma_phys >> 40));

    // 2. Stream 256-byte Heavy-Secure IMEM blocks (`IMEM = bit 4 | SECURE = bit 2 | SIZE_256B = 6 << 8`)
    const usize aligned_bytes = (booter_blob.size() + 255u) & ~usize{255u};
    const usize imem_bytes = (aligned_bytes > 16384u) ? 16384u : aligned_bytes;
    for (usize off = 0u; off < imem_bytes; off += 256u) {
        bar0.write32(kRegPsecDmaTrfMOffs, as<u32>(off));
        bar0.write32(kRegPsecDmaTrfFOffs, as<u32>(off));
        bar0.write32(kRegPsecDmaTrfCmd, (6u << 8) | (1u << 4) | (1u << 2));
        for (u32 spin = 0u; spin < 1000u; ++spin) {
            if ((bar0.read32(kRegPsecDmaTrfCmd) & 0x02u) == 0u) break;
            bar0.udelay(1u);
        }
    }

    // 3. Pass `GspFwWprMeta` physical address via SEC2 Mailbox0/1 (`wpr_start..wpr_end` live inside `wpr_meta`),
    //    set Boot Vector 0, and launch Heavy-Secure `booter_load` on `NV_PSEC` to unlock & program PLM WPR2!
    keel::discard(wpr_start);
    keel::discard(wpr_end);
    bar0.write32(kRegPsecMailbox0, as<u32>(wpr_meta_phys & 0xFFFFFFFFULL));
    bar0.write32(kRegPsecMailbox1, as<u32>(wpr_meta_phys >> 32));
    bar0.write32(kRegPsecBootVec, 0u);
    bar0.write32(kRegPsecCpuCtl, 0x00000002u); // STARTCPU

    for (u32 spin = 0u; spin < 20000u; ++spin) {
        if ((bar0.read32(kRegPsecCpuCtl) & 0x00000010u) != 0u) { // HALTED (clean HS completion)
            m_sec2_executed = true;
            return Error::ok();
        }
        bar0.udelay(5u);
    }
    return Error{ErrorCode::TimedOut, 0};
}

Error NvidiaGspClient::init(PageBitmapAllocator& pages,
                            GpuMmioIo& bar0,
                            const NvidiaChipInfo& chip,
                            u64 total_vram_bytes,
                            bool preserve_display_scanout,
                            ByteRef gsp_firmware_blob,
                            bool allow_simulated_when_no_fw,
                            ByteRef booter_load_blob) noexcept {
    shutdown();
    if (bar0.window_size() < 0x200000u || total_vram_bytes < (kDefaultWpr2Carveout * 2ULL)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    if (!gsp_firmware_blob.empty()) {
        if (!validate_gsp_firmware_header(gsp_firmware_blob)) {
            return Error{ErrorCode::InvalidData, 0};
        }
        const Error re = m_radix3.build(pages, gsp_firmware_blob);
        if (!re.is_ok()) return re;
    } else if (!allow_simulated_when_no_fw) {
        return Error{ErrorCode::NotFound, 0};
    }

    auto wm = DmaBuffer::alloc(pages, 1u, 1u);
    auto cr = DmaBuffer::alloc(pages, kGspRingPages, 1u);
    auto sr = DmaBuffer::alloc(pages, kGspRingPages, 1u);
    if (!wm.is_ok() || !cr.is_ok() || !sr.is_ok()) {
        shutdown();
        return Error{ErrorCode::Overflow, 0};
    }
    m_wpr_meta = keel::move(wm.value());
    m_cmd_ring = keel::move(cr.value());
    m_stat_ring = keel::move(sr.value());
    mem_set(m_wpr_meta.virt(), 0, m_wpr_meta.size_bytes());
    mem_set(m_cmd_ring.virt(), 0, m_cmd_ring.size_bytes());
    mem_set(m_stat_ring.virt(), 0, m_stat_ring.size_bytes());

    m_mmio = &bar0;
    m_chip = chip;
    m_wpr2_bytes = kDefaultWpr2Carveout;
    const u64 wpr_start = total_vram_bytes - m_wpr2_bytes;

    GspFwWprMetaLayout meta{};
    meta.magic = kWprMetaMagic;
    meta.revision = 1ULL;
    meta.sysmem_addr_of_radix3 = m_radix3.root_phys();
    meta.size_of_radix3_image = as<u64>(m_radix3.image_size());
    meta.sysmem_addr_of_cmd_ring = m_cmd_ring.phys();
    meta.sysmem_addr_of_stat_ring = m_stat_ring.phys();
    meta.gsp_fw_wpr_start = wpr_start;
    meta.gsp_fw_wpr_end = total_vram_bytes;
    meta.preserve_display_scanout = preserve_display_scanout ? 1u : 0u;
    meta.chipset_code = chip.chipset;
    mem_copy(m_wpr_meta.virt(), &meta, sizeof(meta));
    dma_wmb();

    if (!gsp_firmware_blob.empty()) {
        // On real Turing/Ampere/Ada/Blackwell silicon, WPR2 (`0x1FA824`) is PLM Level-3 protected and can ONLY
        // be configured by running Heavy-Secure `booter_load` ucode on `NV_PSEC` (`0x840000`).
        if ((bar0.read32(kRegFbWpr2AddrLo) & 1u) == 0u) {
            if (!booter_load_blob.empty()) {
                const Error se = execute_sec2_booter_load(
                    pages, bar0, booter_load_blob, m_wpr_meta.phys(), wpr_start, total_vram_bytes);
                if (!se.is_ok() && !allow_simulated_when_no_fw) {
                    shutdown();
                    return se;
                }
            } else {
                // Fallback direct write only succeeds in unlocked pre-WPR / host MMIO environments
                bar0.write32(kRegFbWpr2AddrLo, as<u32>((wpr_start >> 12) << 4) | 1u);
                bar0.write32(kRegFbWpr2AddrHi, as<u32>((total_vram_bytes >> 12) << 4));
            }
        }
        bar0.write32(kRegPgspMailbox0, as<u32>(m_wpr_meta.phys() & 0xFFFFFFFFULL));
        bar0.write32(kRegPgspMailbox1, as<u32>(m_wpr_meta.phys() >> 32));
        bar0.write32(kRegPriscvBcrCtrl, 0x00000001u); // Select RISC-V GSP core
        bar0.write32(kRegPgspCpuCtl, 0x00000002u);    // STARTCPU

        // Poll Status Ring slot 1 (`offset 0x1000`) for `GSP_INIT_DONE` (`0x1002`)
        bool init_done = false;
        for (u32 spin = 0u; spin < 50000u; ++spin) {
            dma_rmb();
            GspVrpcMsgHeader hdr{};
            mem_copy(&hdr, m_stat_ring.virt() + kGspElemSize, sizeof(hdr));
            if (hdr.rpc_magic == kVrpcMagic && hdr.function_id == kEventGspInitDone) {
                bar0.write32(kRegPgspQueueTail1, 1u);
                init_done = true;
                break;
            }
            bar0.udelay(10u);
        }
        if (!init_done && !allow_simulated_when_no_fw) {
            shutdown();
            return Error{ErrorCode::TimedOut, 0};
        }
        m_hw_booted = init_done;
        m_simulated = !init_done;
    } else {
        m_simulated = true;
    }

    m_ready = true;

    // Bootstrap RM root client & system configuration (preserving NVDisplay scanout if active).
    u32 sys_payload[4]{
        as<u32>(chip.chipset),
        preserve_display_scanout ? 1u : 0u,
        as<u32>(total_vram_bytes >> 20),
        m_root_client_h,
    };
    const Error e1 = send_rpc(kRpcSetSystemInfo, ByteRef(reinterpret_cast<const u8*>(sys_payload), sizeof(sys_payload)));
    if (!e1.is_ok()) { shutdown(); return e1; }
    const Error e2 = send_rpc(kRpcAllocRootClient, ByteRef(reinterpret_cast<const u8*>(&m_root_client_h), sizeof(u32)));
    if (!e2.is_ok()) { shutdown(); return e2; }
    const Error e3 = send_rpc(kRpcAllocDevice, ByteRef(reinterpret_cast<const u8*>(sys_payload), sizeof(sys_payload)));
    if (!e3.is_ok()) { shutdown(); return e3; }

    return Error::ok();
}

void NvidiaGspClient::shutdown() noexcept {
    m_stat_ring.reset();
    m_cmd_ring.reset();
    m_wpr_meta.reset();
    m_radix3.reset();
    m_mmio = nullptr;
    m_wpr2_bytes = 0u;
    m_cmd_write_idx = 0u;
    m_rpc_seq = 0u;
    m_hw_booted = false;
    m_sec2_executed = false;
    m_simulated = false;
    m_ready = false;
}

Error NvidiaGspClient::send_rpc(u32 function_id, ByteRef payload) noexcept {
    if (!m_ready || !m_mmio || !m_cmd_ring.is_valid()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (payload.size() + sizeof(GspVrpcMsgHeader) > kGspElemSize) {
        return Error{ErrorCode::Overflow, 0};
    }
    const u32 slot = (m_cmd_write_idx % kGspRingSlots) + 1u; // Slots 1..15
    u8* dst = m_cmd_ring.virt() + as<usize>(slot) * kGspElemSize;
    mem_set(dst, 0, kGspElemSize);

    GspVrpcMsgHeader hdr{};
    hdr.seq_num = ++m_rpc_seq;
    hdr.elem_count = 1u;
    hdr.rpc_magic = kVrpcMagic;
    hdr.function_id = function_id;
    hdr.payload_bytes = as<u32>(payload.size());
    if (!payload.empty()) {
        mem_copy(dst + sizeof(hdr), payload.data(), payload.size());
    }
    hdr.checksum = compute_vrpc_checksum(dst + sizeof(hdr), payload.size()) ^ hdr.function_id ^ hdr.seq_num;
    mem_copy(dst, &hdr, sizeof(hdr));

    ++m_cmd_write_idx;
    // Update shared command queue write index in slot 0 header + ring PGSP doorbell
    mem_copy(m_cmd_ring.virt(), &m_cmd_write_idx, sizeof(m_cmd_write_idx));
    dma_wmb();
    m_mmio->write32(kRegPgspQueueHead0, m_cmd_write_idx);
    return Error::ok();
}

Result<u32> NvidiaGspClient::rpc_alloc_tsg(u64 pdb_phys,
                                           GpuContextPriority priority,
                                           u32& out_work_submit_token_compute,
                                           u32& out_work_submit_token_copy) noexcept {
    if (!m_ready) return Error{ErrorCode::InvalidArgument, 0};
    const u32 tsg_h = m_next_tsg_h++;
    const u32 tok_comp = m_next_token++;
    const u32 tok_copy = m_next_token++;

    struct AllocTsgPayload {
        u32 client_h;
        u32 tsg_h;
        u64 pdb_phys;
        u32 timeslice_us;
        u32 preemption_mode; // 1 = CTA / Workgroup-level preemption (0 B extra VRAM!)
        u32 compute_token;
        u32 copy_token;
    } msg{
        m_root_client_h,
        tsg_h,
        pdb_phys,
        timeslice_us_for_priority(priority),
        1u,
        tok_comp,
        tok_copy,
    };

    const Error e = send_rpc(kRpcAllocCtxTsg, ByteRef(reinterpret_cast<const u8*>(&msg), sizeof(msg)));
    if (!e.is_ok()) return e;

    out_work_submit_token_compute = tok_comp;
    out_work_submit_token_copy = tok_copy;
    return tsg_h;
}

Error NvidiaGspClient::rpc_bind_channel(u32 tsg_handle,
                                        u16 engine_class,
                                        u64 inst_block_phys,
                                        u64 userd_phys,
                                        u32 work_submit_token) noexcept {
    struct BindChanPayload {
        u32 client_h;
        u32 tsg_h;
        u32 engine_class;
        u32 submit_token;
        u64 inst_block_phys;
        u64 userd_phys;
    } msg{
        m_root_client_h,
        tsg_handle,
        as<u32>(engine_class),
        work_submit_token,
        inst_block_phys,
        userd_phys,
    };
    return send_rpc(kRpcAllocChannelDma, ByteRef(reinterpret_cast<const u8*>(&msg), sizeof(msg)));
}

Error NvidiaGspClient::rpc_reset_tsg(u32 tsg_handle) noexcept {
    u32 msg[2]{m_root_client_h, tsg_handle};
    return send_rpc(kRpcResetTsg, ByteRef(reinterpret_cast<const u8*>(msg), sizeof(msg)));
}

Error NvidiaGspClient::rpc_free_tsg(u32 tsg_handle) noexcept {
    u32 msg[2]{m_root_client_h, tsg_handle};
    return send_rpc(kRpcFreeObject, ByteRef(reinterpret_cast<const u8*>(msg), sizeof(msg)));
}

} // namespace cmdeck
