#include "cmdeck/drivers/nvidia_compute.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

namespace {

// GV100+ (`NV_MMU_VER2`) PDE / PTE bit layout (`open-gpu-doc` `dev_mmu.ref.txt`):
// - Bit 0: IS_PTE (`0` for PDE directory pointer, `1` for valid PTE leaf including 2 MiB Huge PTE in PDE0)
// - Bits [2:1]: APERTURE (`0` = INVALID in PDE / VIDMEM in PTE; in PDE `1`=VIDMEM, `2`=SYSMEM_COH, `3`=SYSMEM_NCOH;
//               in PTE `0`=VIDMEM, `2`=SYSMEM_COH, `3`=SYSMEM_NCOH)
// - Bit 3: VOL (`1` = volatile/coherent snooped L2 bypass)
// - Bit 5: PRIVILEGE (`0` = strictly User / Non-Privileged!)
// - Bit 6: READ_ONLY (`1` = RO, `0` = RW)
// - Bits [51:8]: Physical 4 KiB page frame (`(phys_addr >> 12) << 8`)
// - Bits [63:56]: PTE KIND (`0x00` = Generic / Pitch linear memory on Turing/Ampere/Ada/Blackwell)
constexpr u64 kMmuBitIsPteOrValid = 1ULL << 0;
constexpr u64 kMmuBitVol = 1ULL << 3;
constexpr u64 kMmuBitPrivilege = 1ULL << 5;
constexpr u64 kMmuBitReadOnly = 1ULL << 6;
constexpr u64 kMmuAddrMask = 0x000FFFFFFFFFFF00ULL; // bits [51:8]

// GPU MMU TLB Invalidate PRI registers (`BAR0 + 0x100CB8` / `0x100CBC` / `0x100CC4`)
constexpr usize kRegMmuInvalidatePdb = 0x100CB8u;
constexpr usize kRegMmuInvalidate = 0x100CBCu;
constexpr usize kRegMmuInvalidatePdbHi = 0x100CC4u;

// NV_RAMIN (4 KiB Instance Block) offsets (`open-gpu-doc` `dev_ram.ref.txt`)
constexpr usize kRaminGpFifoBaseLo = 0x0048u;
constexpr usize kRaminGpFifoBaseHi = 0x004Cu;
constexpr usize kRaminPdbTargetLo = 0x0200u;
constexpr usize kRaminPdbHi = 0x0204u;
constexpr usize kRaminVaLimitLo = 0x0208u;
constexpr usize kRaminVaLimitHi = 0x020Cu;
constexpr usize kRaminUserdLo = 0x0220u;
constexpr usize kRaminUserdHi = 0x0224u;

[[nodiscard]] constexpr u64 encode_pde_sys_coh(u64 table_phys) noexcept {
    const u64 frame = (table_phys >> 12) & 0x00000FFFFFFFFFFFULL;
    return (frame << 8) | (2ULL << 1) | kMmuBitVol; // IS_PTE=0, APERTURE=2 (SYSMEM_COH), VOL=1
}

[[nodiscard]] constexpr u64 decode_entry_phys(u64 entry) noexcept {
    return ((entry & kMmuAddrMask) >> 8) << 12;
}

[[nodiscard]] constexpr u64 encode_pte(u64 phys_addr,
                                       NvidiaMmuAperture aperture,
                                       bool writable) noexcept {
    u64 ap_bits = 0ULL;
    u64 vol_bit = 0ULL;
    if (aperture == NvidiaMmuAperture::VidMem) {
        ap_bits = 0ULL; // NV_MMU_VER2_PTE_APERTURE_VIDEO_MEMORY = 0
    } else if (aperture == NvidiaMmuAperture::SysMemCoherent) {
        ap_bits = 2ULL; // SYSTEM_COHERENT_MEMORY = 2
        vol_bit = kMmuBitVol;
    } else {
        ap_bits = 3ULL; // SYSTEM_NON_COHERENT_MEMORY = 3
    }
    const u64 frame = (phys_addr >> 12) & 0x00000FFFFFFFFFFFULL;
    u64 pte = kMmuBitIsPteOrValid | (ap_bits << 1) | vol_bit | (frame << 8);
    // Notice kMmuBitPrivilege (bit 5) is strictly 0 (Non-Privileged user access)!
    if (!writable) {
        pte |= kMmuBitReadOnly;
    }
    return pte;
}

[[nodiscard]] constexpr NvidiaMmuAperture decode_pte_aperture(u64 pte) noexcept {
    const u64 ap = (pte >> 1) & 0x3ULL;
    if (ap == 0ULL) return NvidiaMmuAperture::VidMem;
    if (ap == 2ULL) return NvidiaMmuAperture::SysMemCoherent;
    if (ap == 3ULL) return NvidiaMmuAperture::SysMemNonCoherent;
    return NvidiaMmuAperture::Invalid;
}

[[nodiscard]] constexpr u64 align_up_u64(u64 val, u64 align) noexcept {
    return (align <= 1ULL) ? val : ((val + align - 1ULL) & ~(align - 1ULL));
}

void write_le32_ib(u8* base, usize off, u32 v) noexcept {
    mem_copy(base + off, &v, sizeof(v));
}

[[nodiscard]] constexpr u32 log2_pow2_u32(u32 v) noexcept {
    u32 r = 0u;
    while ((v >> (r + 1u)) != 0u) ++r;
    return r;
}

} // namespace

// ============================================================================
// NvidiaMmu49
// ============================================================================

Error NvidiaMmu49::init(PageBitmapAllocator& pages) noexcept {
    shutdown();
    m_pages = &pages;
    m_next_va = 0x0000000100000000ULL;
    m_pdb_virt = alloc_table_page(m_pdb_phys);
    if (!m_pdb_virt || m_pdb_phys == 0u) {
        m_pages = nullptr;
        return Error{ErrorCode::Overflow, 0};
    }
    return Error::ok();
}

void NvidiaMmu49::shutdown() noexcept {
    m_free_va_spans.clear();
    m_free_tables.clear();
    m_tables.clear();
    m_pdb_phys = 0u;
    m_pdb_virt = nullptr;
    m_pages = nullptr;
}

u8* NvidiaMmu49::alloc_table_page(u64& out_phys) noexcept {
    out_phys = 0u;
    if (!m_pages) return nullptr;
    if (!m_free_tables.empty()) {
        const u64 reused_phys = m_free_tables.back();
        m_free_tables.pop_back();
        if (u8* reused_virt = phys_to_virt(reused_phys)) {
            mem_set(reused_virt, 0, PageBitmapAllocator::kPageSize);
            out_phys = reused_phys;
            return reused_virt;
        }
    }
    auto dr = DmaBuffer::alloc(*m_pages, 1u, 1u);
    if (!dr.is_ok()) return nullptr;
    DmaBuffer buf = keel::move(dr.value());
    out_phys = buf.phys();
    u8* virt = buf.virt();
    mem_set(virt, 0, PageBitmapAllocator::kPageSize);
    m_tables.push_back(keel::move(buf));
    return virt;
}

u8* NvidiaMmu49::phys_to_virt(u64 phys) const noexcept {
    if (phys == 0u) return nullptr;
    for (usize i = 0u; i < m_tables.size(); ++i) {
        if (m_tables[i].phys() == phys) {
            return m_tables[i].virt();
        }
    }
    return nullptr;
}

u8* NvidiaMmu49::ensure_pde_child(u64* parent_table, usize index) noexcept {
    const u64 cur = parent_table[index];
    if ((cur & 0x6ULL) != 0ULL && (cur & kMmuBitIsPteOrValid) == 0ULL) {
        return phys_to_virt(decode_entry_phys(cur));
    }
    u64 child_phys = 0u;
    u8* child_virt = alloc_table_page(child_phys);
    if (!child_virt) return nullptr;
    parent_table[index] = encode_pde_sys_coh(child_phys);
    return child_virt;
}

u64* NvidiaMmu49::ensure_pte4k_table(u8* pde0_bytes, usize pde0_index) noexcept {
    u64* slot = reinterpret_cast<u64*>(pde0_bytes + pde0_index * 16u);
    // If slot[0] was previously a 2 MiB Huge PTE, clear it before installing a 4 KiB Small PT.
    if ((slot[0] & kMmuBitIsPteOrValid) != 0ULL) {
        slot[0] = 0ULL;
    }
    const u64 q1 = slot[1];
    if ((q1 & 0x6ULL) != 0ULL && (q1 & kMmuBitIsPteOrValid) == 0ULL) {
        return reinterpret_cast<u64*>(phys_to_virt(decode_entry_phys(q1)));
    }
    u64 pt_phys = 0u;
    u8* pt_virt = alloc_table_page(pt_phys);
    if (!pt_virt) return nullptr;
    slot[1] = encode_pde_sys_coh(pt_phys);
    return reinterpret_cast<u64*>(pt_virt);
}

u64 NvidiaMmu49::alloc_va_range(u64 size_bytes, u64 alignment) noexcept {
    if (size_bytes == 0u) return 0u;
    const u64 eff_align = (alignment < kPageSize4K) ? kPageSize4K : alignment;
    const u64 aligned_sz = align_up_u64(size_bytes, kPageSize4K);
    const u64 span_needed = aligned_sz + kPageSize4K; // Includes 4 KiB unmapped guard page

    // 1. Search coalesced VA free-list first (`first-fit` with alignment splitting)
    for (usize i = 0u; i < m_free_va_spans.size(); ++i) {
        const u64 s_base = m_free_va_spans[i].base;
        const u64 s_end = s_base + m_free_va_spans[i].size;
        const u64 cand = align_up_u64(s_base, eff_align);
        if (cand >= s_end || (s_end - cand) < span_needed) continue;

        const u64 prefix = cand - s_base;
        const u64 suffix = (s_end - cand) - span_needed;
        if (prefix > 0u && suffix > 0u) {
            m_free_va_spans[i].size = prefix;
            VaSpan tail{cand + span_needed, suffix};
            m_free_va_spans.push_back(VaSpan{});
            for (usize k = m_free_va_spans.size() - 1u; k > i + 1u; --k) {
                m_free_va_spans[k] = m_free_va_spans[k - 1u];
            }
            m_free_va_spans[i + 1u] = tail;
        } else if (prefix > 0u) {
            m_free_va_spans[i].size = prefix;
        } else if (suffix > 0u) {
            m_free_va_spans[i].base = cand + span_needed;
            m_free_va_spans[i].size = suffix;
        } else {
            for (usize k = i; k + 1u < m_free_va_spans.size(); ++k) {
                m_free_va_spans[k] = m_free_va_spans[k + 1u];
            }
            m_free_va_spans.pop_back();
        }
        return cand;
    }

    // 2. Bump monotonic watermark if no recycled VA span fits
    const u64 aligned_va = align_up_u64(m_next_va, eff_align);
    if (aligned_va + span_needed >= kVaLimitBytes) {
        return 0u;
    }
    m_next_va = aligned_va + span_needed;
    return aligned_va;
}

void NvidiaMmu49::free_va_range(u64 gpu_va, u64 size_bytes) noexcept {
    if (gpu_va == 0u || size_bytes == 0u) return;
    const u64 base = gpu_va & ~(kPageSize4K - 1ULL);
    const u64 span_sz = align_up_u64(size_bytes, kPageSize4K) + kPageSize4K; // Include trailing 4 KiB guard page

    // Insert sorted by `base` and coalesce adjacent/overlapping free intervals.
    usize pos = 0u;
    while (pos < m_free_va_spans.size() && m_free_va_spans[pos].base < base) {
        ++pos;
    }
    m_free_va_spans.push_back(VaSpan{});
    for (usize k = m_free_va_spans.size() - 1u; k > pos; --k) {
        m_free_va_spans[k] = m_free_va_spans[k - 1u];
    }
    m_free_va_spans[pos] = VaSpan{base, span_sz};

    usize cur = 0u;
    while (cur + 1u < m_free_va_spans.size()) {
        const u64 cur_end = m_free_va_spans[cur].base + m_free_va_spans[cur].size;
        if (cur_end >= m_free_va_spans[cur + 1u].base) {
            const u64 next_end = m_free_va_spans[cur + 1u].base + m_free_va_spans[cur + 1u].size;
            if (next_end > cur_end) {
                m_free_va_spans[cur].size = next_end - m_free_va_spans[cur].base;
            }
            for (usize k = cur + 1u; k + 1u < m_free_va_spans.size(); ++k) {
                m_free_va_spans[k] = m_free_va_spans[k + 1u];
            }
            m_free_va_spans.pop_back();
        } else {
            ++cur;
        }
    }
}

Error NvidiaMmu49::map_huge_2m(u64 gpu_va,
                               u64 phys_addr,
                               usize count_2m,
                               NvidiaMmuAperture aperture,
                               bool writable) noexcept {
    if (!is_initialized() || aperture == NvidiaMmuAperture::Invalid) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if ((gpu_va & (kPageSize2M - 1ULL)) != 0ULL || (phys_addr & (kPageSize2M - 1ULL)) != 0ULL) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    auto* pde3 = reinterpret_cast<u64*>(m_pdb_virt);
    for (usize i = 0u; i < count_2m; ++i) {
        const u64 va = gpu_va + as<u64>(i) * kPageSize2M;
        const u64 pa = phys_addr + as<u64>(i) * kPageSize2M;
        if (va >= kVaLimitBytes) return Error{ErrorCode::OutOfRange, 0};

        const usize i3 = as<usize>((va >> 47) & 0x3ULL);
        const usize i2 = as<usize>((va >> 38) & 0x1FFULL);
        const usize i1 = as<usize>((va >> 29) & 0x1FFULL);
        const usize i0 = as<usize>((va >> 21) & 0xFFULL);

        u8* pde2 = ensure_pde_child(pde3, i3);
        if (!pde2) return Error{ErrorCode::Overflow, 0};
        u8* pde1 = ensure_pde_child(reinterpret_cast<u64*>(pde2), i2);
        if (!pde1) return Error{ErrorCode::Overflow, 0};
        u8* pde0 = ensure_pde_child(reinterpret_cast<u64*>(pde1), i1);
        if (!pde0) return Error{ErrorCode::Overflow, 0};

        u64* dual_slot = reinterpret_cast<u64*>(pde0 + i0 * 16u);
        dual_slot[0] = encode_pte(pa, aperture, writable);
        dual_slot[1] = 0ULL;
    }
    dma_wmb();
    return Error::ok();
}

Error NvidiaMmu49::map_pages_4k(u64 gpu_va,
                                u64 phys_addr,
                                usize count_4k,
                                NvidiaMmuAperture aperture,
                                bool writable) noexcept {
    if (!is_initialized() || aperture == NvidiaMmuAperture::Invalid) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if ((gpu_va & (kPageSize4K - 1ULL)) != 0ULL || (phys_addr & (kPageSize4K - 1ULL)) != 0ULL) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    auto* pde3 = reinterpret_cast<u64*>(m_pdb_virt);
    for (usize i = 0u; i < count_4k; ++i) {
        const u64 va = gpu_va + as<u64>(i) * kPageSize4K;
        const u64 pa = phys_addr + as<u64>(i) * kPageSize4K;
        if (va >= kVaLimitBytes) return Error{ErrorCode::OutOfRange, 0};

        const usize i3 = as<usize>((va >> 47) & 0x3ULL);
        const usize i2 = as<usize>((va >> 38) & 0x1FFULL);
        const usize i1 = as<usize>((va >> 29) & 0x1FFULL);
        const usize i0 = as<usize>((va >> 21) & 0xFFULL);
        const usize ipt = as<usize>((va >> 12) & 0x1FFULL);

        u8* pde2 = ensure_pde_child(pde3, i3);
        if (!pde2) return Error{ErrorCode::Overflow, 0};
        u8* pde1 = ensure_pde_child(reinterpret_cast<u64*>(pde2), i2);
        if (!pde1) return Error{ErrorCode::Overflow, 0};
        u8* pde0 = ensure_pde_child(reinterpret_cast<u64*>(pde1), i1);
        if (!pde0) return Error{ErrorCode::Overflow, 0};
        u64* pt4k = ensure_pte4k_table(pde0, i0);
        if (!pt4k) return Error{ErrorCode::Overflow, 0};

        pt4k[ipt] = encode_pte(pa, aperture, writable);
    }
    dma_wmb();
    return Error::ok();
}

Error NvidiaMmu49::map_range(u64 gpu_va,
                             u64 phys_addr,
                             u64 size_bytes,
                             NvidiaMmuAperture aperture,
                             bool writable) noexcept {
    if (size_bytes == 0u) return Error::ok();
    u64 cur_va = gpu_va;
    u64 cur_pa = phys_addr;
    u64 rem = align_up_u64(size_bytes, kPageSize4K);
    while (rem > 0u) {
        if (rem >= kPageSize2M &&
            (cur_va & (kPageSize2M - 1ULL)) == 0ULL &&
            (cur_pa & (kPageSize2M - 1ULL)) == 0ULL) {
            const usize n2m = as<usize>(rem / kPageSize2M);
            const Error e = map_huge_2m(cur_va, cur_pa, n2m, aperture, writable);
            if (!e.is_ok()) return e;
            const u64 adv = as<u64>(n2m) * kPageSize2M;
            cur_va += adv;
            cur_pa += adv;
            rem -= adv;
        } else {
            const u64 next_2m = align_up_u64(cur_va + 1ULL, kPageSize2M);
            const u64 chunk = ((next_2m - cur_va) < rem &&
                               ((cur_pa + (next_2m - cur_va)) & (kPageSize2M - 1ULL)) == 0ULL)
                                  ? (next_2m - cur_va)
                                  : rem;
            const usize n4k = as<usize>(chunk / kPageSize4K);
            const Error e = map_pages_4k(cur_va, cur_pa, n4k, aperture, writable);
            if (!e.is_ok()) return e;
            const u64 adv = as<u64>(n4k) * kPageSize4K;
            cur_va += adv;
            cur_pa += adv;
            rem -= adv;
        }
    }
    return Error::ok();
}

void NvidiaMmu49::unmap_range(u64 gpu_va, u64 size_bytes) noexcept {
    if (!is_initialized() || size_bytes == 0u) return;
    u64 cur_va = gpu_va & ~(kPageSize4K - 1ULL);
    u64 rem = align_up_u64(size_bytes, kPageSize4K);
    auto* pde3 = reinterpret_cast<const u64*>(m_pdb_virt);
    while (rem > 0u && cur_va < kVaLimitBytes) {
        const usize i3 = as<usize>((cur_va >> 47) & 0x3ULL);
        const usize i2 = as<usize>((cur_va >> 38) & 0x1FFULL);
        const usize i1 = as<usize>((cur_va >> 29) & 0x1FFULL);
        const usize i0 = as<usize>((cur_va >> 21) & 0xFFULL);
        const usize ipt = as<usize>((cur_va >> 12) & 0x1FFULL);

        const u64 e3 = pde3[i3];
        u8* pde2 = ((e3 & 0x6ULL) != 0ULL) ? phys_to_virt(decode_entry_phys(e3)) : nullptr;
        u8* pde1 = nullptr;
        u8* pde0 = nullptr;
        if (pde2) {
            const u64 e2 = reinterpret_cast<const u64*>(pde2)[i2];
            if ((e2 & 0x6ULL) != 0ULL) pde1 = phys_to_virt(decode_entry_phys(e2));
        }
        if (pde1) {
            const u64 e1 = reinterpret_cast<const u64*>(pde1)[i1];
            if ((e1 & 0x6ULL) != 0ULL) pde0 = phys_to_virt(decode_entry_phys(e1));
        }
        if (pde0) {
            u64* slot = reinterpret_cast<u64*>(pde0 + i0 * 16u);
            if ((slot[0] & kMmuBitIsPteOrValid) != 0ULL) {
                slot[0] = 0ULL;
                const u64 step = (rem >= kPageSize2M) ? kPageSize2M : rem;
                cur_va += step;
                rem -= step;
                continue;
            }
            if ((slot[1] & 0x6ULL) != 0ULL) {
                const u64 pt_phys = decode_entry_phys(slot[1]);
                if (auto* pt4k = reinterpret_cast<u64*>(phys_to_virt(pt_phys))) {
                    pt4k[ipt] = 0ULL;
                    // Reclaim the 4 KiB PTE4K leaf table immediately if all 512 PTEs are now empty!
                    if (ipt == 511u || rem <= kPageSize4K) {
                        bool any_live = false;
                        for (usize e = 0u; e < 512u; ++e) {
                            if (pt4k[e] != 0ULL) {
                                any_live = true;
                                break;
                            }
                        }
                        if (!any_live) {
                            slot[1] = 0ULL;
                            m_free_tables.push_back(pt_phys);
                        }
                    }
                }
            }
        }
        cur_va += kPageSize4K;
        rem = (rem >= kPageSize4K) ? (rem - kPageSize4K) : 0ULL;
    }
    dma_wmb();
}

Optional<NvidiaMmuTranslation> NvidiaMmu49::translate(u64 gpu_va) const noexcept {
    if (!is_initialized() || gpu_va >= kVaLimitBytes) return {};
    const usize i3 = as<usize>((gpu_va >> 47) & 0x3ULL);
    const usize i2 = as<usize>((gpu_va >> 38) & 0x1FFULL);
    const usize i1 = as<usize>((gpu_va >> 29) & 0x1FFULL);
    const usize i0 = as<usize>((gpu_va >> 21) & 0xFFULL);
    const usize ipt = as<usize>((gpu_va >> 12) & 0x1FFULL);

    const u64 e3 = reinterpret_cast<const u64*>(m_pdb_virt)[i3];
    if ((e3 & 0x6ULL) == 0ULL) return {};
    const u8* pde2 = phys_to_virt(decode_entry_phys(e3));
    if (!pde2) return {};

    const u64 e2 = reinterpret_cast<const u64*>(pde2)[i2];
    if ((e2 & 0x6ULL) == 0ULL) return {};
    const u8* pde1 = phys_to_virt(decode_entry_phys(e2));
    if (!pde1) return {};

    const u64 e1 = reinterpret_cast<const u64*>(pde1)[i1];
    if ((e1 & 0x6ULL) == 0ULL) return {};
    const u8* pde0 = phys_to_virt(decode_entry_phys(e1));
    if (!pde0) return {};

    const u64* slot = reinterpret_cast<const u64*>(pde0 + i0 * 16u);
    if ((slot[0] & kMmuBitIsPteOrValid) != 0ULL) {
        const u64 pte = slot[0];
        NvidiaMmuTranslation tr{};
        tr.phys_addr = decode_entry_phys(pte) + (gpu_va & (kPageSize2M - 1ULL));
        tr.aperture = decode_pte_aperture(pte);
        tr.is_huge_2m = true;
        tr.writable = ((pte & kMmuBitReadOnly) == 0ULL);
        tr.privileged = ((pte & kMmuBitPrivilege) != 0ULL);
        return tr;
    }

    if ((slot[1] & 0x6ULL) == 0ULL) return {};
    const u8* pt_bytes = phys_to_virt(decode_entry_phys(slot[1]));
    if (!pt_bytes) return {};
    const u64 pte = reinterpret_cast<const u64*>(pt_bytes)[ipt];
    if ((pte & kMmuBitIsPteOrValid) == 0ULL) return {};

    NvidiaMmuTranslation tr{};
    tr.phys_addr = decode_entry_phys(pte) + (gpu_va & (kPageSize4K - 1ULL));
    tr.aperture = decode_pte_aperture(pte);
    tr.is_huge_2m = false;
    tr.writable = ((pte & kMmuBitReadOnly) == 0ULL);
    tr.privileged = ((pte & kMmuBitPrivilege) != 0ULL);
    return tr;
}

void NvidiaMmu49::format_ramin_instance_block(MutByteRef inst_4k,
                                              u64 userd_phys,
                                              u64 gpfifo_gpu_va,
                                              u32 gpfifo_entries_pow2) const noexcept {
    if (inst_4k.size() < 4096u) return;
    mem_set(inst_4k.data(), 0, 4096u);

    // GPFIFO ring base VA & log2(entries) (`0x0048..0x004C`)
    const u32 log2_entries = log2_pow2_u32(gpfifo_entries_pow2 > 0u ? gpfifo_entries_pow2 : 512u);
    write_le32_ib(inst_4k.data(), kRaminGpFifoBaseLo, as<u32>(gpfifo_gpu_va & 0xFFFFF000ULL));
    write_le32_ib(inst_4k.data(),
                  kRaminGpFifoBaseHi,
                  as<u32>((gpfifo_gpu_va >> 32) & 0x0001FFFFULL) | (log2_entries << 20));

    // Root 49-bit PDB (`0x0200..0x0204`): TARGET=SYS_MEM_COHERENT (2) | VOL (bit 2) |
    // USE_VER2_PT_FORMAT (bit 10) | BIG_PAGE_SIZE_64KB (bit 11) | (pdb_phys & 0xFFFFF000)
    const u32 pdb_lo = as<u32>(m_pdb_phys & 0xFFFFF000ULL) | 0x00000C06u;
    const u32 pdb_hi = as<u32>(m_pdb_phys >> 32);
    write_le32_ib(inst_4k.data(), kRaminPdbTargetLo, pdb_lo);
    write_le32_ib(inst_4k.data(), kRaminPdbHi, pdb_hi);

    // 49-bit VA limit (`(1ULL << 49) - 1`)
    write_le32_ib(inst_4k.data(), kRaminVaLimitLo, 0xFFFFF000u);
    write_le32_ib(inst_4k.data(), kRaminVaLimitHi, 0x0001FFFFu);

    // USERD control block pointer (`SYS_MEM_COHERENT = 2`)
    write_le32_ib(inst_4k.data(), kRaminUserdLo, as<u32>(userd_phys & 0xFFFFFF00ULL) | 0x2u);
    write_le32_ib(inst_4k.data(), kRaminUserdHi, as<u32>(userd_phys >> 32));
    dma_wmb();
}

void NvidiaMmu49::flush_tlb(GpuMmioIo& bar0, u64 pdb_phys) noexcept {
    if (bar0.window_size() < 0x101000u) return;
    // Aperture = SYS_MEM_COHERENT (2) | PDB frame[31:12]
    bar0.write32(kRegMmuInvalidatePdb, as<u32>(pdb_phys & 0xFFFFF000ULL) | 0x2u);
    bar0.write32(kRegMmuInvalidatePdbHi, as<u32>(pdb_phys >> 32));
    // TRIGGER (bit 31) | ALL_VA (bit 0) | ONE_PDB (0)
    bar0.write32(kRegMmuInvalidate, 0x80000001u);
    for (u32 spin = 0u; spin < 256u; ++spin) {
        if ((bar0.read32(kRegMmuInvalidate) & 0x80000000u) == 0u) break;
        bar0.udelay(1u);
    }
}

// ============================================================================
// NvidiaVramAllocator
// ============================================================================

Error NvidiaVramAllocator::init(u64 total_vram_bytes,
                                u64 reserved_low_display_bytes,
                                u64 reserved_high_gsp_bytes) noexcept {
    shutdown();
    const u64 low_aligned = align_up_u64(reserved_low_display_bytes, kHugeSize);
    const u64 high_aligned = align_up_u64(reserved_high_gsp_bytes, kHugeSize);
    if (total_vram_bytes <= low_aligned + high_aligned + kHugeSize) {
        return Error{ErrorCode::Overflow, 0};
    }
    m_total_bytes = total_vram_bytes;
    m_reserved_low = low_aligned;
    m_reserved_high = high_aligned;
    m_pool_base = low_aligned;
    m_usable_bytes = (total_vram_bytes - high_aligned) - low_aligned;
    m_used_bytes = 0u;
    m_next_handle = 1u;

    VramBlock root{};
    root.handle = 0u;
    root.offset = m_pool_base;
    root.size = m_usable_bytes;
    root.ref_count = 0u;
    root.free = true;
    m_blocks.push_back(root);
    return Error::ok();
}

void NvidiaVramAllocator::shutdown() noexcept {
    m_blocks.clear();
    m_total_bytes = 0u;
    m_reserved_low = 0u;
    m_reserved_high = 0u;
    m_pool_base = 0u;
    m_usable_bytes = 0u;
    m_used_bytes = 0u;
}

u64 NvidiaVramAllocator::free_bytes() const noexcept {
    return (m_usable_bytes >= m_used_bytes) ? (m_usable_bytes - m_used_bytes) : 0ULL;
}

Result<u64> NvidiaVramAllocator::alloc_block(u64 size_bytes, bool prefer_2m, u64& out_phys_offset) noexcept {
    out_phys_offset = 0u;
    if (size_bytes == 0u || !is_initialized()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    const u64 align = (prefer_2m && size_bytes >= kHugeSize) ? kHugeSize : kChunkSize;
    const u64 req_size = align_up_u64(size_bytes, (align == kHugeSize) ? kHugeSize : kChunkSize);

    auto try_fit = [&](u64 req_align) noexcept -> Optional<u64> {
        for (usize i = 0u; i < m_blocks.size(); ++i) {
            if (!m_blocks[i].free) continue;
            const u64 b_start = m_blocks[i].offset;
            const u64 b_end = b_start + m_blocks[i].size;
            const u64 aligned_start = align_up_u64(b_start, req_align);
            if (aligned_start >= b_end || (b_end - aligned_start) < req_size) continue;

            const u64 prefix = aligned_start - b_start;
            const u64 suffix = (b_end - aligned_start) - req_size;
            const u64 handle = m_next_handle++;

            if (prefix > 0u) {
                m_blocks[i].size = prefix;
                VramBlock alloc_b{};
                alloc_b.handle = handle;
                alloc_b.offset = aligned_start;
                alloc_b.size = req_size;
                alloc_b.ref_count = 1u;
                alloc_b.free = false;
                // Insert after i
                m_blocks.push_back(VramBlock{});
                for (usize k = m_blocks.size() - 1u; k > i + 1u; --k) {
                    m_blocks[k] = m_blocks[k - 1u];
                }
                m_blocks[i + 1u] = alloc_b;
                if (suffix > 0u) {
                    VramBlock tail{};
                    tail.offset = aligned_start + req_size;
                    tail.size = suffix;
                    tail.free = true;
                    m_blocks.push_back(VramBlock{});
                    for (usize k = m_blocks.size() - 1u; k > i + 2u; --k) {
                        m_blocks[k] = m_blocks[k - 1u];
                    }
                    m_blocks[i + 2u] = tail;
                }
            } else {
                m_blocks[i].handle = handle;
                m_blocks[i].offset = aligned_start;
                m_blocks[i].size = req_size;
                m_blocks[i].ref_count = 1u;
                m_blocks[i].free = false;
                if (suffix > 0u) {
                    VramBlock tail{};
                    tail.offset = aligned_start + req_size;
                    tail.size = suffix;
                    tail.free = true;
                    m_blocks.push_back(VramBlock{});
                    for (usize k = m_blocks.size() - 1u; k > i + 1u; --k) {
                        m_blocks[k] = m_blocks[k - 1u];
                    }
                    m_blocks[i + 1u] = tail;
                }
            }
            m_used_bytes += req_size;
            out_phys_offset = aligned_start;
            return handle;
        }
        return {};
    };

    if (const auto h = try_fit(align); h.has_value()) {
        return h.value();
    }
    if (align > kChunkSize) {
        if (const auto h4 = try_fit(kChunkSize); h4.has_value()) {
            return h4.value();
        }
    }
    return Error{ErrorCode::Overflow, 0};
}

Error NvidiaVramAllocator::retain_block(u64 block_handle) noexcept {
    if (block_handle == 0u) return Error{ErrorCode::InvalidArgument, 0};
    for (usize i = 0u; i < m_blocks.size(); ++i) {
        if (!m_blocks[i].free && m_blocks[i].handle == block_handle) {
            ++m_blocks[i].ref_count;
            return Error::ok();
        }
    }
    return Error{ErrorCode::NotFound, 0};
}

Error NvidiaVramAllocator::release_block(u64 block_handle) noexcept {
    if (block_handle == 0u) return Error{ErrorCode::InvalidArgument, 0};
    for (usize i = 0u; i < m_blocks.size(); ++i) {
        if (!m_blocks[i].free && m_blocks[i].handle == block_handle) {
            if (m_blocks[i].ref_count > 1u) {
                --m_blocks[i].ref_count;
                return Error::ok();
            }
            m_used_bytes = (m_used_bytes >= m_blocks[i].size) ? (m_used_bytes - m_blocks[i].size) : 0ULL;
            m_blocks[i].handle = 0u;
            m_blocks[i].ref_count = 0u;
            m_blocks[i].free = true;

            // Coalesce adjacent free spans.
            usize cur = 0u;
            while (cur + 1u < m_blocks.size()) {
                if (m_blocks[cur].free && m_blocks[cur + 1u].free &&
                    m_blocks[cur].offset + m_blocks[cur].size == m_blocks[cur + 1u].offset) {
                    m_blocks[cur].size += m_blocks[cur + 1u].size;
                    for (usize k = cur + 1u; k + 1u < m_blocks.size(); ++k) {
                        m_blocks[k] = m_blocks[k + 1u];
                    }
                    m_blocks.pop_back();
                } else {
                    ++cur;
                }
            }
            return Error::ok();
        }
    }
    return Error{ErrorCode::NotFound, 0};
}

Optional<u64> NvidiaVramAllocator::block_phys_offset(u64 block_handle) const noexcept {
    for (usize i = 0u; i < m_blocks.size(); ++i) {
        if (!m_blocks[i].free && m_blocks[i].handle == block_handle) return m_blocks[i].offset;
    }
    return {};
}

Optional<u64> NvidiaVramAllocator::block_size_bytes(u64 block_handle) const noexcept {
    for (usize i = 0u; i < m_blocks.size(); ++i) {
        if (!m_blocks[i].free && m_blocks[i].handle == block_handle) return m_blocks[i].size;
    }
    return {};
}

u32 NvidiaVramAllocator::block_ref_count(u64 block_handle) const noexcept {
    for (usize i = 0u; i < m_blocks.size(); ++i) {
        if (!m_blocks[i].free && m_blocks[i].handle == block_handle) return m_blocks[i].ref_count;
    }
    return 0u;
}

} // namespace cmdeck
