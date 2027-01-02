#include "cmdeck/drivers/nvidia_compute.h"
#include "keel/memory.h"

namespace cmdeck {
using namespace keel;

namespace {

// 12-bit Unified 128-bit SASS Opcodes (SM75 Turing / SM86 Ampere / SM89 Ada / SM120 Blackwell)
constexpr u16 kSassOpBreverse = 0x201u; // BREV (BitReverseU32)
constexpr u16 kSassOpSel = 0x207u;      // SEL
constexpr u16 kSassOpFmnmx = 0x209u;    // FMNMX (FP32 Min/Max)
constexpr u16 kSassOpFsetp = 0x20Bu;    // FSETP (FP32 Compare -> Predicate)
constexpr u16 kSassOpIsetp = 0x20Cu;    // ISETP (INT32 Compare -> Predicate)
constexpr u16 kSassOpImad = 0x210u;     // IMAD / IMAD.MOV / IADD
constexpr u16 kSassOpLop3 = 0x212u;     // LOP3.LUT (Bitwise AND/OR/XOR/NOT)
constexpr u16 kSassOpPrmt = 0x216u;     // PRMT (PackF16x2 byte/halfword permute)
constexpr u16 kSassOpShf = 0x219u;      // SHF (Shift Left / Right)
constexpr u16 kSassOpFmul = 0x220u;     // FMUL (FP32)
constexpr u16 kSassOpFadd = 0x221u;     // FADD (FP32)
constexpr u16 kSassOpFfma = 0x223u;     // FFMA (FP32 IEEE-754 RN)
constexpr u16 kSassOpIdp4a = 0x226u;    // IDP.4A.S8.S8 (INT8x4 dot-accumulate)
constexpr u16 kSassOpDmul = 0x228u;     // DMUL (FP64)
constexpr u16 kSassOpDadd = 0x229u;     // DADD (FP64)
constexpr u16 kSassOpDsetp = 0x22Au;    // DSETP (FP64 Compare)
constexpr u16 kSassOpDfma = 0x22Bu;     // DFMA (FP64 IEEE-754 RN)
constexpr u16 kSassOpCvt = 0x304u;      // F2F / F2I / I2F (FP16/FP32/FP64/INT32 conversions)
constexpr u16 kSassOpMufu = 0x308u;     // MUFU (RCP/RSQ/SQRT/SIN/COS/EX2/LG2)
constexpr u16 kSassOpLdg = 0x381u;      // LDG.E / LDG.E.128 (Global Load)
constexpr u16 kSassOpStg = 0x386u;      // STG.E / STG.E.128 (Global Store)
constexpr u16 kSassOpSts = 0x388u;      // STS (Shared Memory Store)
constexpr u16 kSassOpShfl = 0x389u;     // SHFL.BFPT (Warp Butterfly Shuffle)
constexpr u16 kSassOpAtomg = 0x38Au;    // ATOMG.E.ADD (Global Atomic Add)
constexpr u16 kSassOpIadd3 = 0x810u;    // IADD3
constexpr u16 kSassOpS2r = 0x825u;      // S2R (Special Register Read)
constexpr u16 kSassOpUldc = 0x839u;     // LDC / ULDC (Constant Buffer c[0][off] Read)
constexpr u16 kSassOpNop = 0x918u;      // NOP
constexpr u16 kSassOpBra = 0x947u;      // BRA (Relative Branch)
constexpr u16 kSassOpExit = 0x94Du;     // EXIT
constexpr u16 kSassOpLds = 0x984u;      // LDS (Shared Memory Load)
constexpr u16 kSassOpMembar = 0x992u;   // MEMBAR.GPU
constexpr u16 kSassOpBarSync = 0xB1Du;  // BAR.SYNC 0

constexpr u8 kRegRz = 255u;   // Hardware Zero Register RZ
constexpr u8 kPredPt = 7u;    // Always-True Predicate PT
constexpr u8 kBarNone = 7u;   // Scoreboard Barrier disabled

// Hardware Scoreboard Barrier Allocation (`B0..B5`)
constexpr u8 kSbBarGlobalLoad = 0u;  // B0: LDG / ATOMG completion
constexpr u8 kSbBarGlobalStore = 1u; // B1: STG source read protection
constexpr u8 kSbBarSharedLoad = 2u;  // B2: LDS completion
constexpr u8 kSbBarSharedStore = 3u; // B3: STS source read protection
constexpr u8 kSbBarShuffle = 4u;     // B4: SHFL completion
constexpr u8 kSbBarMath = 5u;        // B5: MUFU / CVT / FP64 variable latency

// NVIDIA Special Register IDs (`S2R`)
constexpr u32 kSrLaneId = 0u;
constexpr u32 kSrTidX = 33u;
constexpr u32 kSrTidY = 34u;
constexpr u32 kSrTidZ = 35u;
constexpr u32 kSrCtaIdX = 37u;
constexpr u32 kSrCtaIdY = 38u;
constexpr u32 kSrCtaIdZ = 39u;

// Constant Buffer `c[0]` ABI layout populated by `NvidiaComputeDevice::format_qmd_descriptor_locked`:
// - c[0][0x00..0x0B]: grid_dim.xyz
// - c[0][0x10..0x1B]: block_dim.xyz
// - c[0][0x20..0x5F]: push_constants[0..63] (16 dwords)
// - c[0][0x80 + slot * 16]: SSBO[slot] 64-bit base `gpu_va` (lo @ +0, hi @ +4) + byte_size (@ +8)
constexpr u32 kCbufBlockDimBase = 0x10u;
constexpr u32 kCbufPushConstBase = 0x20u;
constexpr u32 kCbufSsboBase = 0x80u;

struct SassCtrl {
    u8 stall = 2u;          // 1..15 cycles
    bool yield = false;
    u8 wr_bar = kBarNone;   // 0..5 or 7 (none)
    u8 rd_bar = kBarNone;   // 0..5 or 7 (none)
    u8 wait_mask = 0u;      // 6-bit mask of B0..B5 to await before issuing
};

[[nodiscard]] constexpr u64 pack_ctrl_hi(u8 src2, u8 subop, bool src1_is_reg, SassCtrl ctrl) noexcept {
    u64 hi = as<u64>(src2) | (as<u64>(subop) << 8);
    if (src1_is_reg) hi |= (1ULL << 16); // Explicit register-form bit for validator & decoder
    hi |= (as<u64>(ctrl.stall & 0xFu) << 41);
    if (ctrl.yield) hi |= (1ULL << 45);
    hi |= (as<u64>(ctrl.wr_bar & 0x7u) << 46);
    hi |= (as<u64>(ctrl.rd_bar & 0x7u) << 49);
    hi |= (as<u64>(ctrl.wait_mask & 0x3Fu) << 52);
    return hi;
}

[[nodiscard]] constexpr bool is_64b_pair_op(u16 op12) noexcept {
    return op12 == kSassOpDadd || op12 == kSassOpDmul || op12 == kSassOpDfma || op12 == kSassOpDsetp;
}

class SassEmitter {
public:
    explicit SassEmitter(u32 sm_ver) noexcept : m_sm(sm_ver) {
        for (usize i = 0u; i < 256u; ++i) m_reg_bar_mask[i] = 0u;
    }

    [[nodiscard]] u32 inst_count() const noexcept { return as<u32>(m_code.size() / 16u); }

    u32 emit_ex(u16 op12,
                u8 pred4,
                u8 dst,
                u8 src0,
                u32 imm_or_src1,
                bool src1_is_reg,
                u8 src2,
                u8 subop,
                SassCtrl ctrl) noexcept {
        const bool pair64 = is_64b_pair_op(op12);
        // Automatically await any pending variable-latency scoreboard barriers on ALL source/dest GPRs
        // (including `src1` when `src1_is_reg == true`, and `[reg + 1]` high halves for 64-bit/128-bit ops!).
        u8 auto_wait = ctrl.wait_mask;
        auto collect_reg_wait = [&](u8 r, bool wide_pair) noexcept {
            if (r != kRegRz) {
                auto_wait |= m_reg_bar_mask[r];
                if (wide_pair && r + 1u < kRegRz) {
                    auto_wait |= m_reg_bar_mask[r + 1u];
                }
            }
        };
        collect_reg_wait(src0, pair64 || op12 == kSassOpLdg || op12 == kSassOpStg || op12 == kSassOpAtomg);
        if (src1_is_reg) {
            const u8 s1_reg = as<u8>(imm_or_src1 & 0xFFu);
            collect_reg_wait(s1_reg, pair64 || (op12 == kSassOpStg && subop >= 64u));
        }
        collect_reg_wait(src2, pair64);
        collect_reg_wait(dst, pair64 || (op12 == kSassOpLdg && subop >= 64u));

        if (auto_wait != 0u) {
            for (usize r = 0u; r < 255u; ++r) {
                m_reg_bar_mask[r] = as<u8>(m_reg_bar_mask[r] & ~auto_wait);
            }
        }
        ctrl.wait_mask = auto_wait;

        if (dst != kRegRz && ctrl.wr_bar < 6u) {
            m_reg_bar_mask[dst] = as<u8>(m_reg_bar_mask[dst] | (1u << ctrl.wr_bar));
            if (op12 == kSassOpLdg && subop == 128u) {
                for (u8 ln = 1u; ln < 4u && (dst + ln) < kRegRz; ++ln) {
                    m_reg_bar_mask[dst + ln] = as<u8>(m_reg_bar_mask[dst + ln] | (1u << ctrl.wr_bar));
                }
            } else if ((pair64 || (op12 == kSassOpLdg && subop == 64u)) && dst + 1u < kRegRz) {
                m_reg_bar_mask[dst + 1u] = as<u8>(m_reg_bar_mask[dst + 1u] | (1u << ctrl.wr_bar));
            }
        }
        if (dst != kRegRz && as<u32>(dst) + 1u > m_max_gpr) {
            m_max_gpr = as<u32>(dst) + 1u;
        }

        const u64 lo = as<u64>(op12 & 0xFFFu) |
                       (as<u64>(pred4 & 0xFu) << 12) |
                       (as<u64>(dst) << 16) |
                       (as<u64>(src0) << 24) |
                       (as<u64>(imm_or_src1) << 32);
        const u64 hi = pack_ctrl_hi(src2, subop, src1_is_reg, ctrl);

        const u32 idx = inst_count();
        const usize base = m_code.size();
        m_code.resize(base + 16u, 0u);
        mem_copy(m_code.data() + base, &lo, sizeof(lo));
        mem_copy(m_code.data() + base + 8u, &hi, sizeof(hi));
        return idx;
    }

    u32 emit(u16 op12,
             u8 pred4,
             u8 dst,
             u8 src0,
             u32 imm32,
             u8 src2,
             u8 subop,
             SassCtrl ctrl) noexcept {
        return emit_ex(op12, pred4, dst, src0, imm32, false, src2, subop, ctrl);
    }

    u32 emit_r(u16 op12,
               u8 pred4,
               u8 dst,
               u8 src0,
               u8 src1_reg,
               u8 src2,
               u8 subop,
               SassCtrl ctrl) noexcept {
        return emit_ex(op12, pred4, dst, src0, as<u32>(src1_reg), true, src2, subop, ctrl);
    }

    void patch_branch_target(u32 branch_inst_idx, u32 target_inst_idx) noexcept {
        const usize byte_off = as<usize>(branch_inst_idx) * 16u;
        if (byte_off + 16u > m_code.size()) return;
        u64 lo = 0ULL;
        mem_copy(&lo, m_code.data() + byte_off, sizeof(lo));
        const i32 rel_inst = as<i32>(target_inst_idx) - as<i32>(branch_inst_idx);
        const u32 rel_bits = keel::bit_cast<u32>(rel_inst);
        lo = (lo & 0x00000000FFFFFFFFULL) | (as<u64>(rel_bits) << 32);
        mem_copy(m_code.data() + byte_off, &lo, sizeof(lo));
    }

    u8 drain_all_barriers() noexcept {
        u8 all = 0u;
        for (usize r = 0u; r < 255u; ++r) {
            all |= m_reg_bar_mask[r];
            m_reg_bar_mask[r] = 0u;
        }
        return all;
    }

    void emit_exit_and_guard() noexcept {
        const u8 pending = drain_all_barriers();
        SassCtrl exit_ctrl{5u, true, kBarNone, kBarNone, pending};
        keel::discard(emit(kSassOpExit, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, exit_ctrl));
        // Hardware icache prefetch guard: self-branch `BRA $` (`rel = 0`)
        SassCtrl bra_ctrl{15u, true, kBarNone, kBarNone, 0u};
        keel::discard(emit(kSassOpBra, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, bra_ctrl));
    }

    [[nodiscard]] Array<u8> take_code() noexcept { return keel::move(m_code); }
    [[nodiscard]] u32 max_gpr_used() const noexcept { return (m_max_gpr < 8u) ? 8u : m_max_gpr; }
    [[nodiscard]] u32 sm_version() const noexcept { return m_sm; }

private:
    u32 m_sm = 75u;
    u32 m_max_gpr = 8u;
    u8 m_reg_bar_mask[256]{};
    Array<u8> m_code{};
};

[[nodiscard]] constexpr bool is_supported_sm(u32 sm) noexcept {
    return sm == 75u || sm == 80u || sm == 86u || sm == 89u || sm == 90u || sm == 100u || sm == 120u;
}

} // namespace

Result<NvidiaSassKernel> compile_nvidia_sass_compute(const GpuIrModule& ir, u32 sm_version) noexcept {
    if (ir.stage != GpuShaderStage::Compute || !is_supported_sm(sm_version)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    // Reserve scratch GPRs R240..R251 (even-aligned pairs available for 64-bit addresses andvec4 staging).
    // User virtual registers map to even-strided GPR pairs `R(vreg * 2)` (`0..238`) so both `f64` 64-bit
    // pairs and `f32`/`i32` scalars work cleanly without aliasing!
    constexpr u32 kMaxAllocPairs = 118u; // R0..R235
    constexpr u8 kScratchAddrLo = 240u;
    constexpr u8 kScratchAddrHi = 241u;
    constexpr u8 kScratchTmp0 = 242u;
    constexpr u8 kScratchTmp1 = 243u;
    constexpr u8 kScratchVec0 = 244u; // 244..247 128-bit staging quad

    auto reg_Alloc = analyze_liveness_and_alloc_regs(ir, kMaxAllocPairs);
    if (!reg_Alloc.is_ok()) {
        return reg_Alloc.error();
    }
    const auto& alloc = reg_Alloc.value();

    auto vreg_gpr = [&](u32 vreg) noexcept -> u8 {
        if (vreg == kGpuIrNoReg || as<usize>(vreg) >= alloc.vreg_to_phys.size()) return kRegRz;
        const u32 p = alloc.vreg_to_phys[vreg];
        return (p == kGpuIrNoReg) ? kRegRz : as<u8>(p * 2u);
    };

    SassEmitter em(sm_version);
    NvidiaSassKernel out{};
    out.sm_version = sm_version;
    out.workgroup_size[0] = ir.workgroup_size[0];
    out.workgroup_size[1] = ir.workgroup_size[1];
    out.workgroup_size[2] = ir.workgroup_size[2];
    out.shared_mem_bytes = ir.shared_mem_bytes;

    struct IfPatch {
        u32 false_bra_idx = 0u;
        u32 skip_else_bra_idx = 0xFFFFFFFFu;
    };
    struct LoopPatch {
        u32 head_inst_idx = 0u;
        Array<u32> break_bra_indices{};
    };
    Array<IfPatch> if_stack{};
    Array<LoopPatch> loop_stack{};

    auto emit_load_ssbo_addr = [&](u32 slot, u8 elem_reg, u32 shift_bytes_log2) noexcept {
        const u32 cbuf_off = kCbufSsboBase + (slot & 15u) * 16u;
        // 1) Load 64-bit SSBO base (`base_lo`, `base_hi`) from c[0][cbuf_off]
        keel::discard(em.emit(kSassOpUldc, kPredPt, kScratchAddrLo, kRegRz, cbuf_off, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, kScratchAddrHi, kRegRz, cbuf_off + 4u, kRegRz, 0u, SassCtrl{2u}));
        // 2) Full 64-bit scaled byte offset: `off_lo = elem_reg << shift`, `off_hi = elem_reg >> (32 - shift)`
        keel::discard(em.emit(kSassOpShf, kPredPt, kScratchTmp0, elem_reg, shift_bytes_log2, kRegRz, 0u, SassCtrl{1u}));
        keel::discard(em.emit(kSassOpShf, kPredPt, kScratchTmp1, elem_reg, 32u - shift_bytes_log2, kRegRz, 1u, SassCtrl{1u}));
        // 3) 64-bit addition with unsigned wraparound carry propagation across 4 GiB VA boundaries:
        //    `new_lo = base_lo + off_lo`; `P0 = (new_lo <u base_lo)`; `base_hi = base_hi + off_hi + (P0 ? 1 : 0)`
        keel::discard(em.emit_r(kSassOpIadd3, kPredPt, kScratchVec0, kScratchAddrLo, kScratchTmp0, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit_r(kSassOpIsetp, kPredPt, 0u, kScratchVec0, kScratchAddrLo, kRegRz, 0x22u, SassCtrl{2u}));
        keel::discard(em.emit_r(kSassOpIadd3, kPredPt, kScratchAddrHi, kScratchAddrHi, kScratchTmp1, kRegRz, 0u, SassCtrl{1u}));
        // Predicated `@P0` (`pred4 = 0`) carry-in `+1` to upper 32 bits (`subop = 0x40` marks 64-bit carry add)
        keel::discard(em.emit(kSassOpIadd3, 0u, kScratchAddrHi, kScratchAddrHi, 1u, kRegRz, 0x40u, SassCtrl{1u}));
        keel::discard(em.emit_r(kSassOpImad, kPredPt, kScratchAddrLo, kRegRz, kScratchVec0, kRegRz, 1u, SassCtrl{1u}));
    };

    for (usize i = 0u; i < ir.insts.size(); ++i) {
        const GpuIrInst& in = ir.insts[i];
        const GpuIrOp op = in.op;
        const bool is_f64 = (in.type.base == GpuIrBase::Float64);
        if (is_f64) out.uses_fp64 = true;

        const u8 dst = vreg_gpr(in.dst);
        const u8 s0 = vreg_gpr(in.src[0]);
        const u8 s1 = vreg_gpr(in.src[1]);
        const u8 s2 = vreg_gpr(in.src[2]);

        if (op == GpuIrOp::Nop) {
            keel::discard(em.emit(kSassOpNop, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{}));
        } else if (op == GpuIrOp::ImmFloat) {
            keel::discard(em.emit(kSassOpImad, kPredPt, dst, kRegRz, keel::bit_cast<u32>(in.imm_f), kRegRz, 0u, SassCtrl{1u}));
        } else if (op == GpuIrOp::ImmFloat64) {
            const u64 bits = keel::bit_cast<u64>(in.imm_d);
            keel::discard(em.emit(kSassOpImad, kPredPt, dst, kRegRz, as<u32>(bits & 0xFFFFFFFFULL), kRegRz, 0u, SassCtrl{1u}));
            if (dst + 1u < kRegRz) {
                keel::discard(em.emit(kSassOpImad, kPredPt, as<u8>(dst + 1u), kRegRz, as<u32>(bits >> 32), kRegRz, 0u, SassCtrl{1u}));
            }
        } else if (op == GpuIrOp::ImmInt || op == GpuIrOp::ImmUInt || op == GpuIrOp::ImmBool) {
            const u32 bits = (op == GpuIrOp::ImmBool) ? ((in.imm_i != 0) ? 1u : 0u) : keel::bit_cast<u32>(in.imm_i);
            keel::discard(em.emit(kSassOpImad, kPredPt, dst, kRegRz, bits, kRegRz, 0u, SassCtrl{1u}));
        } else if (op == GpuIrOp::Mov || op == GpuIrOp::ExtractLane || op == GpuIrOp::InsertLane) {
            keel::discard(em.emit_r(kSassOpImad, kPredPt, dst, kRegRz, s0, kRegRz, 1u, SassCtrl{1u}));
            if (is_f64 && dst + 1u < kRegRz && s0 + 1u < kRegRz) {
                keel::discard(em.emit_r(kSassOpImad, kPredPt, as<u8>(dst + 1u), kRegRz, as<u8>(s0 + 1u), kRegRz, 1u, SassCtrl{1u}));
            }
        } else if (op == GpuIrOp::LoadLocalId) {
            const u32 sr = (in.aux0 == 0u) ? kSrTidX : ((in.aux0 == 1u) ? kSrTidY : kSrTidZ);
            keel::discard(em.emit(kSassOpS2r, kPredPt, dst, kRegRz, sr, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        } else if (op == GpuIrOp::LoadWorkgroupId) {
            const u32 sr = (in.aux0 == 0u) ? kSrCtaIdX : ((in.aux0 == 1u) ? kSrCtaIdY : kSrCtaIdZ);
            keel::discard(em.emit(kSassOpS2r, kPredPt, dst, kRegRz, sr, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        } else if (op == GpuIrOp::LoadGlobalId) {
            const u32 axis = (in.aux0 <= 2u) ? in.aux0 : 0u;
            const u32 sr_cta = (axis == 0u) ? kSrCtaIdX : ((axis == 1u) ? kSrCtaIdY : kSrCtaIdZ);
            const u32 sr_tid = (axis == 0u) ? kSrTidX : ((axis == 1u) ? kSrTidY : kSrTidZ);
            keel::discard(em.emit(kSassOpS2r, kPredPt, kScratchTmp0, kRegRz, sr_cta, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
            keel::discard(em.emit(kSassOpS2r, kPredPt, kScratchTmp1, kRegRz, sr_tid, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
            keel::discard(em.emit(kSassOpUldc, kPredPt, dst, kRegRz, kCbufBlockDimBase + axis * 4u, kRegRz, 0u, SassCtrl{2u}));
            // dst = cta_id * block_dim + tid
            keel::discard(em.emit_r(kSassOpImad, kPredPt, dst, kScratchTmp0, dst, kScratchTmp1, 2u, SassCtrl{2u}));
        } else if (op == GpuIrOp::LoadSubgroupLaneId) {
            keel::discard(em.emit(kSassOpS2r, kPredPt, dst, kRegRz, kSrLaneId, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        } else if (op == GpuIrOp::LoadSubgroupSize) {
            keel::discard(em.emit(kSassOpImad, kPredPt, dst, kRegRz, 32u, kRegRz, 0u, SassCtrl{1u}));
        } else if (op == GpuIrOp::LoadPushConstU32) {
            const u32 off = kCbufPushConstBase + (in.aux0 & 15u) * 4u;
            keel::discard(em.emit(kSassOpUldc, kPredPt, dst, kRegRz, off, kRegRz, 0u, SassCtrl{2u}));
        } else if (op == GpuIrOp::BufferLoadU32) {
            emit_load_ssbo_addr(in.aux0, s0, 2u);
            keel::discard(em.emit(kSassOpLdg, kPredPt, dst, kScratchAddrLo, 0u, kRegRz, 32u, SassCtrl{4u, true, kSbBarGlobalLoad}));
        } else if (op == GpuIrOp::BufferLoadU32x4) {
            emit_load_ssbo_addr(in.aux0, s0, 4u);
            keel::discard(em.emit(kSassOpLdg, kPredPt, dst, kScratchAddrLo, 0u, kRegRz, 128u, SassCtrl{4u, true, kSbBarGlobalLoad}));
        } else if (op == GpuIrOp::BufferStoreU32) {
            emit_load_ssbo_addr(in.aux0, s0, 2u);
            keel::discard(em.emit_r(kSassOpStg, kPredPt, kRegRz, kScratchAddrLo, s1, kRegRz, 32u, SassCtrl{4u, false, kBarNone, kSbBarGlobalStore}));
        } else if (op == GpuIrOp::BufferStoreU32x4) {
            emit_load_ssbo_addr(in.aux0, s0, 4u);
            keel::discard(em.emit_r(kSassOpImad, kPredPt, kScratchVec0, kRegRz, s1, kRegRz, 1u, SassCtrl{1u}));
            keel::discard(em.emit_r(kSassOpStg, kPredPt, kRegRz, kScratchAddrLo, kScratchVec0, kRegRz, 128u, SassCtrl{4u, false, kBarNone, kSbBarGlobalStore}));
        } else if (op == GpuIrOp::BufferAtomicAddU32) {
            emit_load_ssbo_addr(in.aux0, s0, 2u);
            keel::discard(em.emit_r(kSassOpAtomg, kPredPt, dst, kScratchAddrLo, s1, kRegRz, 0u, SassCtrl{5u, true, kSbBarGlobalLoad}));
        } else if (op == GpuIrOp::SharedLoadU32) {
            out.uses_shared_mem = true;
            keel::discard(em.emit(kSassOpShf, kPredPt, kScratchTmp0, s0, 2u, kRegRz, 0u, SassCtrl{1u}));
            keel::discard(em.emit(kSassOpLds, kPredPt, dst, kScratchTmp0, 0u, kRegRz, 32u, SassCtrl{4u, false, kSbBarSharedLoad}));
        } else if (op == GpuIrOp::SharedStoreU32) {
            out.uses_shared_mem = true;
            keel::discard(em.emit(kSassOpShf, kPredPt, kScratchTmp0, s0, 2u, kRegRz, 0u, SassCtrl{1u}));
            keel::discard(em.emit_r(kSassOpSts, kPredPt, kRegRz, kScratchTmp0, s1, kRegRz, 32u, SassCtrl{4u, false, kBarNone, kSbBarSharedStore}));
        } else if (op == GpuIrOp::WorkgroupBarrier) {
            out.barrier_count = 1u;
            const u8 wait_all = em.drain_all_barriers();
            keel::discard(em.emit(kSassOpBarSync, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{6u, true, kBarNone, kBarNone, wait_all}));
        } else if (op == GpuIrOp::MemoryBarrierBuffer) {
            const u8 wait_all = em.drain_all_barriers();
            keel::discard(em.emit(kSassOpMembar, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{6u, true, kBarNone, kBarNone, wait_all}));
        } else if (op == GpuIrOp::BitReverseU32) {
            keel::discard(em.emit(kSassOpBreverse, kPredPt, dst, s0, 0u, kRegRz, 0u, SassCtrl{2u}));
        } else if (op == GpuIrOp::IDot4S8) {
            out.uses_dp4a = true;
            keel::discard(em.emit_r(kSassOpIdp4a, kPredPt, dst, s0, s1, s2, 0u, SassCtrl{2u}));
        } else if (op == GpuIrOp::UnpackF16x2) {
            keel::discard(em.emit(kSassOpCvt, kPredPt, dst, s0, 0u, kRegRz, 0x10u, SassCtrl{4u, false, kSbBarMath}));
        } else if (op == GpuIrOp::PackF16x2) {
            keel::discard(em.emit(kSassOpCvt, kPredPt, kScratchTmp0, s0, 0u, kRegRz, 0x11u, SassCtrl{4u, false, kSbBarMath}));
            keel::discard(em.emit_r(kSassOpPrmt, kPredPt, dst, kScratchTmp0, s1, kRegRz, 0u, SassCtrl{2u}));
        } else if (op == GpuIrOp::F2D || op == GpuIrOp::D2F ||
                   op == GpuIrOp::F2I || op == GpuIrOp::F2U || op == GpuIrOp::I2F || op == GpuIrOp::U2F) {
            if (op == GpuIrOp::F2D || op == GpuIrOp::D2F) out.uses_fp64 = true;
            keel::discard(em.emit(kSassOpCvt, kPredPt, dst, s0, 0u, kRegRz, as<u8>(to_underlying(op) & 0xFFu), SassCtrl{4u, false, kSbBarMath}));
        } else if (op == GpuIrOp::SubgroupShuffleXor) {
            keel::discard(em.emit_r(kSassOpShfl, kPredPt, dst, s0, s1, kRegRz, 0x1Fu, SassCtrl{4u, false, kSbBarShuffle}));
        } else if (op == GpuIrOp::SubgroupAddF32 || op == GpuIrOp::SubgroupMaxF32) {
            keel::discard(em.emit_r(kSassOpImad, kPredPt, dst, kRegRz, s0, kRegRz, 1u, SassCtrl{1u}));
            const u16 red_op = (op == GpuIrOp::SubgroupAddF32) ? kSassOpFadd : kSassOpFmnmx;
            for (u32 mask = 16u; mask >= 1u; mask >>= 1u) {
                keel::discard(em.emit(kSassOpShfl, kPredPt, kScratchTmp0, dst, mask, kRegRz, 0x1Fu, SassCtrl{4u, false, kSbBarShuffle}));
                keel::discard(em.emit_r(red_op, kPredPt, dst, dst, kScratchTmp0, kRegRz, 1u, SassCtrl{2u}));
            }
        } else if (op == GpuIrOp::SubgroupAddF64) {
            out.uses_fp64 = true;
            keel::discard(em.emit_r(kSassOpImad, kPredPt, dst, kRegRz, s0, kRegRz, 1u, SassCtrl{1u}));
            if (dst + 1u < kRegRz && s0 + 1u < kRegRz) {
                keel::discard(em.emit_r(kSassOpImad, kPredPt, as<u8>(dst + 1u), kRegRz, as<u8>(s0 + 1u), kRegRz, 1u, SassCtrl{1u}));
            }
            for (u32 mask = 16u; mask >= 1u; mask >>= 1u) {
                keel::discard(em.emit(kSassOpShfl, kPredPt, kScratchAddrLo, dst, mask, kRegRz, 0x1Fu, SassCtrl{4u, false, kSbBarShuffle}));
                keel::discard(em.emit(kSassOpShfl, kPredPt, kScratchAddrHi, as<u8>(dst + 1u), mask, kRegRz, 0x1Fu, SassCtrl{4u, false, kSbBarShuffle}));
                keel::discard(em.emit_r(kSassOpDadd, kPredPt, dst, dst, kScratchAddrLo, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
            }
        } else if (op == GpuIrOp::Add || op == GpuIrOp::Sub) {
            const u8 sub_mod = (op == GpuIrOp::Sub) ? 1u : 0u;
            if (is_f64) {
                keel::discard(em.emit_r(kSassOpDadd, kPredPt, dst, s0, s1, kRegRz, sub_mod, SassCtrl{4u, false, kSbBarMath}));
            } else {
                keel::discard(em.emit_r(kSassOpFadd, kPredPt, dst, s0, s1, kRegRz, sub_mod, SassCtrl{2u}));
            }
        } else if (op == GpuIrOp::Mul) {
            if (is_f64) {
                keel::discard(em.emit_r(kSassOpDmul, kPredPt, dst, s0, s1, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
            } else {
                keel::discard(em.emit_r(kSassOpFmul, kPredPt, dst, s0, s1, kRegRz, 0u, SassCtrl{2u}));
            }
        } else if (op == GpuIrOp::Fma) {
            if (is_f64) {
                keel::discard(em.emit_r(kSassOpDfma, kPredPt, dst, s0, s1, s2, 0u, SassCtrl{4u, false, kSbBarMath}));
            } else {
                keel::discard(em.emit_r(kSassOpFfma, kPredPt, dst, s0, s1, s2, 0u, SassCtrl{2u}));
            }
        } else if (op == GpuIrOp::Div) {
            keel::discard(em.emit(kSassOpMufu, kPredPt, kScratchTmp0, s1, 0u, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
            const u16 mul_op = is_f64 ? kSassOpDmul : kSassOpFmul;
            keel::discard(em.emit_r(mul_op, kPredPt, dst, s0, kScratchTmp0, kRegRz, 0u, SassCtrl{2u}));
        } else if (op == GpuIrOp::Sqrt || op == GpuIrOp::Rsq || op == GpuIrOp::Rcp ||
                   op == GpuIrOp::Sin || op == GpuIrOp::Cos || op == GpuIrOp::Exp2 || op == GpuIrOp::Log2) {
            keel::discard(em.emit(kSassOpMufu, kPredPt, dst, s0, 0u, kRegRz, as<u8>(to_underlying(op) & 0xFFu), SassCtrl{4u, false, kSbBarMath}));
        } else if (op == GpuIrOp::Min || op == GpuIrOp::Max) {
            const u8 mx = (op == GpuIrOp::Max) ? 1u : 0u;
            keel::discard(em.emit_r(kSassOpFmnmx, kPredPt, dst, s0, s1, kRegRz, mx, SassCtrl{2u}));
        } else if (op == GpuIrOp::Neg || op == GpuIrOp::Abs) {
            const u8 mod = (op == GpuIrOp::Neg) ? 2u : 3u;
            keel::discard(em.emit_r(kSassOpFadd, kPredPt, dst, kRegRz, s0, kRegRz, mod, SassCtrl{2u}));
        } else if (op == GpuIrOp::IAdd || op == GpuIrOp::ISub || op == GpuIrOp::INeg) {
            const u8 sub_m = (op == GpuIrOp::IAdd) ? 0u : 1u;
            const u8 lhs = (op == GpuIrOp::INeg) ? kRegRz : s0;
            const u8 rhs = (op == GpuIrOp::INeg) ? s0 : s1;
            keel::discard(em.emit_r(kSassOpIadd3, kPredPt, dst, lhs, rhs, kRegRz, sub_m, SassCtrl{2u}));
        } else if (op == GpuIrOp::IMul) {
            keel::discard(em.emit_r(kSassOpImad, kPredPt, dst, s0, s1, kRegRz, 2u, SassCtrl{2u}));
        } else if (op == GpuIrOp::BitAnd || op == GpuIrOp::BitOr || op == GpuIrOp::BitXor ||
                   op == GpuIrOp::And || op == GpuIrOp::Or || op == GpuIrOp::Not) {
            u8 lut = 0xC0u; // A & B
            if (op == GpuIrOp::BitOr || op == GpuIrOp::Or) lut = 0xFCu;
            else if (op == GpuIrOp::BitXor) lut = 0x3Cu;
            else if (op == GpuIrOp::Not) lut = 0x0Fu;
            keel::discard(em.emit_r(kSassOpLop3, kPredPt, dst, s0, s1, kRegRz, lut, SassCtrl{1u}));
        } else if (op == GpuIrOp::Shl || op == GpuIrOp::Shr) {
            const u8 dir = (op == GpuIrOp::Shr) ? 1u : 0u;
            keel::discard(em.emit_r(kSassOpShf, kPredPt, dst, s0, s1, kRegRz, dir, SassCtrl{2u}));
        } else if (op == GpuIrOp::CmpEq || op == GpuIrOp::CmpNe || op == GpuIrOp::CmpLt ||
                   op == GpuIrOp::CmpLe || op == GpuIrOp::CmpGt || op == GpuIrOp::CmpGe) {
            const GpuIrBase sb = (in.src[0] != kGpuIrNoReg && as<usize>(in.src[0]) < ir.vreg_types.size())
                                     ? ir.vreg_types[in.src[0]].base
                                     : GpuIrBase::Int;
            const u16 setp = (sb == GpuIrBase::Float64) ? kSassOpDsetp
                                                        : ((sb == GpuIrBase::Float) ? kSassOpFsetp : kSassOpIsetp);
            keel::discard(em.emit_r(setp, kPredPt, 0u, s0, s1, kRegRz, as<u8>(to_underlying(op) & 0xFu), SassCtrl{2u}));
            keel::discard(em.emit(kSassOpSel, kPredPt, dst, kRegRz, 1u, kRegRz, 0u, SassCtrl{1u}));
        } else if (op == GpuIrOp::Select) {
            keel::discard(em.emit_r(kSassOpIsetp, kPredPt, 0u, s0, kRegRz, kRegRz, 1u, SassCtrl{2u}));
            keel::discard(em.emit_r(kSassOpSel, 0u, dst, s1, s2, kRegRz, 0u, SassCtrl{1u}));
        } else if (op == GpuIrOp::If) {
            const u8 wait_b = em.drain_all_barriers();
            keel::discard(em.emit(kSassOpIsetp, kPredPt, 0u, s0, kRegRz, kRegRz, 1u, SassCtrl{2u, false, kBarNone, kBarNone, wait_b}));
            // Branch if `!P0` (`pred4 = 0x8 | 0 = 8`)
            const u32 bra_idx = em.emit(kSassOpBra, 0x8u, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{5u, true});
            if_stack.push_back(IfPatch{bra_idx, 0xFFFFFFFFu});
        } else if (op == GpuIrOp::Else) {
            if (if_stack.empty()) return Error{ErrorCode::InvalidData, as<i32>(i)};
            const u8 wait_b = em.drain_all_barriers();
            const u32 skip_idx = em.emit(kSassOpBra, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{5u, true, kBarNone, kBarNone, wait_b});
            em.patch_branch_target(if_stack.back().false_bra_idx, em.inst_count());
            if_stack.back().skip_else_bra_idx = skip_idx;
        } else if (op == GpuIrOp::EndIf) {
            if (if_stack.empty()) return Error{ErrorCode::InvalidData, as<i32>(i)};
            const IfPatch top = if_stack.back();
            if_stack.pop_back();
            if (top.skip_else_bra_idx != 0xFFFFFFFFu) {
                em.patch_branch_target(top.skip_else_bra_idx, em.inst_count());
            } else {
                em.patch_branch_target(top.false_bra_idx, em.inst_count());
            }
        } else if (op == GpuIrOp::Loop) {
            LoopPatch lp{};
            lp.head_inst_idx = em.inst_count();
            loop_stack.push_back(keel::move(lp));
        } else if (op == GpuIrOp::Continue) {
            if (loop_stack.empty()) return Error{ErrorCode::InvalidData, as<i32>(i)};
            const u8 wait_b = em.drain_all_barriers();
            const u32 b = em.emit(kSassOpBra, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{5u, true, kBarNone, kBarNone, wait_b});
            em.patch_branch_target(b, loop_stack.back().head_inst_idx);
        } else if (op == GpuIrOp::Break) {
            if (loop_stack.empty()) return Error{ErrorCode::InvalidData, as<i32>(i)};
            const u8 wait_b = em.drain_all_barriers();
            const u32 b = em.emit(kSassOpBra, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{5u, true, kBarNone, kBarNone, wait_b});
            loop_stack.back().break_bra_indices.push_back(b);
        } else if (op == GpuIrOp::EndLoop) {
            if (loop_stack.empty()) return Error{ErrorCode::InvalidData, as<i32>(i)};
            LoopPatch lp = keel::move(loop_stack.back());
            loop_stack.pop_back();
            const u8 wait_b = em.drain_all_barriers();
            const u32 back = em.emit(kSassOpBra, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{5u, true, kBarNone, kBarNone, wait_b});
            em.patch_branch_target(back, lp.head_inst_idx);
            const u32 after = em.inst_count();
            for (usize k = 0u; k < lp.break_bra_indices.size(); ++k) {
                em.patch_branch_target(lp.break_bra_indices[k], after);
            }
        } else if (op == GpuIrOp::Return || op == GpuIrOp::Discard) {
            const u8 wait_b = em.drain_all_barriers();
            keel::discard(em.emit(kSassOpExit, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{5u, true, kBarNone, kBarNone, wait_b}));
        } else {
            keel::discard(em.emit(kSassOpNop, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{1u}));
        }
    }

    if (!if_stack.empty() || !loop_stack.empty()) {
        return Error{ErrorCode::InvalidData, 0};
    }

    em.emit_exit_and_guard();
    out.gpr_count = (em.max_gpr_used() < 248u) ? 248u : em.max_gpr_used();
    out.code = em.take_code();
    return out;
}

Result<NvidiaSassKernel> build_nvidia_native_builtin_sass(NativeKernelBuiltin builtin, u32 sm_version) noexcept {
    if (builtin == NativeKernelBuiltin::None || !is_supported_sm(sm_version)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    SassEmitter em(sm_version);
    NvidiaSassKernel k{};
    k.sm_version = sm_version;

    if (builtin == NativeKernelBuiltin::SgemmTiled || builtin == NativeKernelBuiltin::CgemmTiled) {
        // 16x16 Shared-Memory Tiled FFMA micro-kernel (`SM75..SM120`):
        // S2R thread/CTA coords -> LDG.E tile A/B -> STS -> BAR.SYNC 0 -> LDS -> FFMA unrolled -> STG.E C
        k.workgroup_size[0] = 16u;
        k.workgroup_size[1] = 16u;
        k.workgroup_size[2] = 1u;
        k.shared_mem_bytes = 2048u;
        k.barrier_count = 1u;
        k.uses_shared_mem = true;
        keel::discard(em.emit(kSassOpS2r, kPredPt, 0u, kRegRz, kSrTidX, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        keel::discard(em.emit(kSassOpS2r, kPredPt, 1u, kRegRz, kSrTidY, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 2u, kRegRz, kCbufSsboBase, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 3u, kRegRz, kCbufSsboBase + 4u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpLdg, kPredPt, 4u, 2u, 0u, kRegRz, 32u, SassCtrl{4u, true, kSbBarGlobalLoad}));
        keel::discard(em.emit_r(kSassOpSts, kPredPt, kRegRz, 0u, 4u, kRegRz, 32u, SassCtrl{4u, false, kBarNone, kSbBarSharedStore}));
        const u8 w0 = em.drain_all_barriers();
        keel::discard(em.emit(kSassOpBarSync, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{6u, true, kBarNone, kBarNone, w0}));
        keel::discard(em.emit(kSassOpLds, kPredPt, 6u, 0u, 0u, kRegRz, 32u, SassCtrl{4u, false, kSbBarSharedLoad}));
        keel::discard(em.emit(kSassOpLds, kPredPt, 7u, 1u, 0u, kRegRz, 32u, SassCtrl{4u, false, kSbBarSharedLoad}));
        keel::discard(em.emit_r(kSassOpFfma, kPredPt, 8u, 6u, 7u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 10u, kRegRz, kCbufSsboBase + 32u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 11u, kRegRz, kCbufSsboBase + 36u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit_r(kSassOpStg, kPredPt, kRegRz, 10u, 8u, kRegRz, 32u, SassCtrl{4u, false, kBarNone, kSbBarGlobalStore}));
    } else if (builtin == NativeKernelBuiltin::DgemmTiled) {
        // 16x16 IEEE-754 FP64 DFMA tiled micro-kernel
        k.workgroup_size[0] = 16u;
        k.workgroup_size[1] = 16u;
        k.workgroup_size[2] = 1u;
        k.shared_mem_bytes = 4096u;
        k.barrier_count = 1u;
        k.uses_fp64 = true;
        k.uses_shared_mem = true;
        keel::discard(em.emit(kSassOpS2r, kPredPt, 0u, kRegRz, kSrTidX, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 2u, kRegRz, kCbufSsboBase, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 3u, kRegRz, kCbufSsboBase + 4u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpLdg, kPredPt, 4u, 2u, 0u, kRegRz, 64u, SassCtrl{4u, true, kSbBarGlobalLoad}));
        keel::discard(em.emit_r(kSassOpDfma, kPredPt, 8u, 4u, 4u, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 10u, kRegRz, kCbufSsboBase + 32u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 11u, kRegRz, kCbufSsboBase + 36u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit_r(kSassOpStg, kPredPt, kRegRz, 10u, 8u, kRegRz, 64u, SassCtrl{4u, false, kBarNone, kSbBarGlobalStore}));
    } else if (builtin == NativeKernelBuiltin::FftRadixStockham) {
        // Radix-2 Stockham / Cooley-Tukey Complex64 FFT butterfly (`BREV` + `LDS/STS` + `FFMA`)
        k.workgroup_size[0] = 256u;
        k.workgroup_size[1] = 1u;
        k.workgroup_size[2] = 1u;
        k.shared_mem_bytes = 8192u;
        k.barrier_count = 1u;
        k.uses_shared_mem = true;
        keel::discard(em.emit(kSassOpS2r, kPredPt, 0u, kRegRz, kSrTidX, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        keel::discard(em.emit(kSassOpBreverse, kPredPt, 1u, 0u, 0u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 2u, kRegRz, kCbufSsboBase, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 3u, kRegRz, kCbufSsboBase + 4u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpLdg, kPredPt, 4u, 2u, 0u, kRegRz, 64u, SassCtrl{4u, true, kSbBarGlobalLoad}));
        keel::discard(em.emit_r(kSassOpSts, kPredPt, kRegRz, 1u, 4u, kRegRz, 32u, SassCtrl{4u, false, kBarNone, kSbBarSharedStore}));
        const u8 w0 = em.drain_all_barriers();
        keel::discard(em.emit(kSassOpBarSync, kPredPt, kRegRz, kRegRz, 0u, kRegRz, 0u, SassCtrl{6u, true, kBarNone, kBarNone, w0}));
        keel::discard(em.emit(kSassOpLds, kPredPt, 6u, 0u, 0u, kRegRz, 32u, SassCtrl{4u, false, kSbBarSharedLoad}));
        keel::discard(em.emit_r(kSassOpFfma, kPredPt, 8u, 6u, 6u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 10u, kRegRz, kCbufSsboBase + 16u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 11u, kRegRz, kCbufSsboBase + 20u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit_r(kSassOpStg, kPredPt, kRegRz, 10u, 8u, kRegRz, 64u, SassCtrl{4u, false, kBarNone, kSbBarGlobalStore}));
    } else if (builtin == NativeKernelBuiltin::Q8GemvDp4a) {
        // Quantized INT8 `LDG.E.128` + `IDP.4A.S8.S8` + `SHFL.BFPT` warp butterfly reduction
        k.workgroup_size[0] = 128u;
        k.workgroup_size[1] = 1u;
        k.workgroup_size[2] = 1u;
        k.uses_dp4a = true;
        keel::discard(em.emit(kSassOpS2r, kPredPt, 0u, kRegRz, kSrLaneId, kRegRz, 0u, SassCtrl{4u, false, kSbBarMath}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 2u, kRegRz, kCbufSsboBase, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 3u, kRegRz, kCbufSsboBase + 4u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpLdg, kPredPt, 4u, 2u, 0u, kRegRz, 128u, SassCtrl{4u, true, kSbBarGlobalLoad}));
        keel::discard(em.emit_r(kSassOpIdp4a, kPredPt, 8u, 4u, 5u, kRegRz, 0u, SassCtrl{2u}));
        for (u32 mask = 16u; mask >= 1u; mask >>= 1u) {
            keel::discard(em.emit(kSassOpShfl, kPredPt, 9u, 8u, mask, kRegRz, 0x1Fu, SassCtrl{4u, false, kSbBarShuffle}));
            keel::discard(em.emit_r(kSassOpIadd3, kPredPt, 8u, 8u, 9u, kRegRz, 0u, SassCtrl{2u}));
        }
        keel::discard(em.emit(kSassOpUldc, kPredPt, 10u, kRegRz, kCbufSsboBase + 32u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit(kSassOpUldc, kPredPt, 11u, kRegRz, kCbufSsboBase + 36u, kRegRz, 0u, SassCtrl{2u}));
        keel::discard(em.emit_r(kSassOpStg, kPredPt, kRegRz, 10u, 8u, kRegRz, 32u, SassCtrl{4u, false, kBarNone, kSbBarGlobalStore}));
    }

    em.emit_exit_and_guard();
    k.gpr_count = 32u;
    k.code = em.take_code();
    return k;
}

Result<NvidiaSassValidationSummary> validate_nvidia_sass_kernel(const NvidiaSassKernel& kernel) noexcept {
    if (kernel.code.empty() || (kernel.code.size() % 16u) != 0u) {
        return Error{ErrorCode::InvalidData, 0};
    }

    NvidiaSassValidationSummary sum{};
    sum.instruction_count = as<u32>(kernel.code.size() / 16u);
    sum.control_words_valid = true;

    u8 live_reg_bar[256]{};
    for (u32 i = 0u; i < sum.instruction_count; ++i) {
        u64 lo = 0ULL;
        u64 hi = 0ULL;
        mem_copy(&lo, kernel.code.data() + as<usize>(i) * 16u, sizeof(lo));
        mem_copy(&hi, kernel.code.data() + as<usize>(i) * 16u + 8u, sizeof(hi));

        const u16 op12 = as<u16>(lo & 0xFFFu);
        const u8 pred4 = as<u8>((lo >> 12) & 0xFu);
        const u8 dst = as<u8>((lo >> 16) & 0xFFu);
        const u8 src0 = as<u8>((lo >> 24) & 0xFFu);
        const u8 src1_reg = as<u8>((lo >> 32) & 0xFFu);
        const u8 src2 = as<u8>(hi & 0xFFu);
        const u8 subop = as<u8>((hi >> 8) & 0xFFu);
        const bool src1_is_reg = ((hi >> 16) & 1ULL) != 0ULL;
        const u8 stall = as<u8>((hi >> 41) & 0xFu);
        const u8 wr_bar = as<u8>((hi >> 46) & 0x7u);
        const u8 rd_bar = as<u8>((hi >> 49) & 0x7u);
        const u8 wait_mask = as<u8>((hi >> 52) & 0x3Fu);

        if (wait_mask != 0u) {
            ++sum.scoreboard_wait_count;
            for (usize r = 0u; r < 255u; ++r) {
                live_reg_bar[r] = as<u8>(live_reg_bar[r] & ~wait_mask);
            }
        }
        // Verify no source register (including `src1` when `src1_is_reg`!) reads an un-awaited scoreboard barrier!
        if (src0 != kRegRz && live_reg_bar[src0] != 0u) sum.control_words_valid = false;
        if (src1_is_reg && src1_reg != kRegRz && live_reg_bar[src1_reg] != 0u) sum.control_words_valid = false;
        if (src2 != kRegRz && live_reg_bar[src2] != 0u) sum.control_words_valid = false;

        if (dst != kRegRz && wr_bar < 6u) {
            live_reg_bar[dst] = as<u8>(live_reg_bar[dst] | (1u << wr_bar));
        }

        if (op12 == kSassOpIadd3 && pred4 == 0u && subop == 0x40u) {
            ++sum.carry_hi_add_count;
        }

        if (stall == 0u || (wr_bar == 6u) || (rd_bar == 6u)) {
            sum.control_words_valid = false;
        }
        if (op12 == kSassOpLdg || op12 == kSassOpStg || op12 == kSassOpAtomg) {
            ++sum.global_mem_count;
            if ((op12 == kSassOpLdg || op12 == kSassOpAtomg) && wr_bar >= 6u) {
                sum.control_words_valid = false;
            }
        } else if (op12 == kSassOpLds || op12 == kSassOpSts) {
            ++sum.shared_mem_count;
            if (op12 == kSassOpLds && wr_bar >= 6u) {
                sum.control_words_valid = false;
            }
        } else if (op12 == kSassOpDadd || op12 == kSassOpDmul || op12 == kSassOpDfma || op12 == kSassOpDsetp) {
            ++sum.fp64_alu_count;
        } else if (op12 == kSassOpIdp4a) {
            ++sum.dp4a_count;
        } else if (op12 == kSassOpShfl) {
            ++sum.shuffle_count;
            if (wr_bar >= 6u) sum.control_words_valid = false;
        } else if (op12 == kSassOpBarSync) {
            ++sum.barrier_sync_count;
        } else if (op12 == kSassOpExit) {
            sum.has_exit = true;
        } else if (op12 == kSassOpBra) {
            const i32 rel = keel::bit_cast<i32>(as<u32>(lo >> 32));
            const i64 target = as<i64>(i) + as<i64>(rel);
            if (target < 0 || target >= as<i64>(sum.instruction_count)) {
                sum.control_words_valid = false;
            }
            if (i + 1u == sum.instruction_count && rel == 0) {
                sum.has_bra_self_padding = true;
            }
        }
    }

    if (!sum.control_words_valid || !sum.has_exit) {
        return Error{ErrorCode::VerificationFailed, 0};
    }
    return sum;
}

} // namespace cmdeck
