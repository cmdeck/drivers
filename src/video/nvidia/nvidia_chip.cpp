#include "cmdeck/drivers/nvidia_display.h"

namespace cmdeck {
using namespace keel;

namespace {

constexpr usize kRegTuringFbRamCfg = 0x100CE0u;  // GP102/TU102 vidmem size encoding
constexpr usize kRegAmpereFbSizeMib = 0x1183A4u; // GA102/AD102/GB202 vidmem size in MiB

[[nodiscard]] constexpr u32 nominal_sms_for_chipset(u16 chipset) noexcept {
    switch (chipset) {
        case 0x162u: return 68u;  // TU102
        case 0x164u: return 48u;  // TU104
        case 0x166u: return 36u;  // TU106
        case 0x167u: return 16u;  // TU117
        case 0x168u: return 24u;  // TU116
        case 0x172u: return 82u;  // GA102
        case 0x173u: return 60u;  // GA103
        case 0x174u: return 48u;  // GA104
        case 0x176u: return 30u;  // GA106
        case 0x177u: return 20u;  // GA107
        case 0x192u: return 128u; // AD102
        case 0x193u: return 80u;  // AD103
        case 0x194u: return 60u;  // AD104
        case 0x196u: return 36u;  // AD106
        case 0x197u: return 24u;  // AD107
        case 0x1B2u: return 170u; // GB202
        case 0x1B3u: return 84u;  // GB203 (RTX 5080 / RTX 5080 Laptop: 60..84 SMs)
        case 0x1B5u: return 50u;  // GB205
        case 0x1B6u: return 36u;  // GB206
        case 0x1B7u: return 20u;  // GB207
        default: return 32u;
    }
}

[[nodiscard]] constexpr NvidiaChipInfo make_chip_info(NvidiaArch arch,
                                                      u16 chipset,
                                                      u8 revision,
                                                      StringRef fw_dir,
                                                      StringRef name) noexcept {
    NvidiaChipInfo info{};
    info.arch = arch;
    info.chipset = chipset;
    info.revision = revision;
    info.default_sms = nominal_sms_for_chipset(chipset);
    info.needs_gsp_for_3d = true;
    info.firmware_dir = fw_dir;
    info.name = name;
    switch (arch) {
        case NvidiaArch::Turing:
            info.core_class = 0xC57Du;
            info.window_class = 0xC57Eu;
            info.cursor_class = 0xC57Au;
            info.compute_class = 0xC5C0u;
            info.copy_class = 0xC5B5u;
            info.sm_version = 75u;
            info.max_optin_smem_bytes = 65536u;
            break;
        case NvidiaArch::Ampere:
            info.core_class = 0xC67Du;
            info.window_class = 0xC67Eu;
            info.cursor_class = 0xC67Au;
            info.compute_class = 0xC7C0u;
            info.copy_class = 0xC7B5u;
            info.sm_version = 86u;
            info.max_optin_smem_bytes = 101376u;
            break;
        case NvidiaArch::Ada:
            info.core_class = 0xC77Du;
            info.window_class = 0xC67Eu;
            info.cursor_class = 0xC67Au;
            info.compute_class = 0xC9C0u;
            info.copy_class = 0xC7B5u;
            info.sm_version = 89u;
            info.max_optin_smem_bytes = 101376u;
            break;
        case NvidiaArch::Blackwell:
            info.core_class = 0xC87Du;
            info.window_class = 0xC87Eu;
            info.cursor_class = 0xC87Au;
            info.compute_class = 0xCBC0u;
            info.copy_class = 0xC9B5u;
            info.sm_version = 120u;
            info.max_optin_smem_bytes = 101376u;
            break;
        case NvidiaArch::Unknown:
            break;
    }
    return info;
}

[[nodiscard]] constexpr Optional<NvidiaChipInfo> info_from_chipset(u16 chipset, u8 rev) noexcept {
    switch (chipset) {
        // Turing (GTX 16 / RTX 20 / Quadro RTX)
        case 0x162u: return make_chip_info(NvidiaArch::Turing, chipset, rev, "tu102", "NVIDIA Turing TU102 (NVDisplay 4.0)");
        case 0x164u: return make_chip_info(NvidiaArch::Turing, chipset, rev, "tu104", "NVIDIA Turing TU104 (NVDisplay 4.0)");
        case 0x166u: return make_chip_info(NvidiaArch::Turing, chipset, rev, "tu106", "NVIDIA Turing TU106 (NVDisplay 4.0)");
        case 0x167u: return make_chip_info(NvidiaArch::Turing, chipset, rev, "tu117", "NVIDIA Turing TU117 (NVDisplay 4.0)");
        case 0x168u: return make_chip_info(NvidiaArch::Turing, chipset, rev, "tu116", "NVIDIA Turing TU116 (NVDisplay 4.0)");

        // Ampere (RTX 30 / RTX A-series; note 0x170 = GA100 datacenter compute-only excluded)
        case 0x172u: return make_chip_info(NvidiaArch::Ampere, chipset, rev, "ga102", "NVIDIA Ampere GA102 (NVDisplay 4.1)");
        case 0x173u: return make_chip_info(NvidiaArch::Ampere, chipset, rev, "ga103", "NVIDIA Ampere GA103 (NVDisplay 4.1)");
        case 0x174u: return make_chip_info(NvidiaArch::Ampere, chipset, rev, "ga104", "NVIDIA Ampere GA104 (NVDisplay 4.1)");
        case 0x176u: return make_chip_info(NvidiaArch::Ampere, chipset, rev, "ga106", "NVIDIA Ampere GA106 (NVDisplay 4.1)");
        case 0x177u: return make_chip_info(NvidiaArch::Ampere, chipset, rev, "ga107", "NVIDIA Ampere GA107 (NVDisplay 4.1)");

        // Ada Lovelace (RTX 40 / RTX Ada Generation)
        case 0x192u: return make_chip_info(NvidiaArch::Ada, chipset, rev, "ad102", "NVIDIA Ada AD102 (NVDisplay 4.2)");
        case 0x193u: return make_chip_info(NvidiaArch::Ada, chipset, rev, "ad103", "NVIDIA Ada AD103 (NVDisplay 4.2)");
        case 0x194u: return make_chip_info(NvidiaArch::Ada, chipset, rev, "ad104", "NVIDIA Ada AD104 (NVDisplay 4.2)");
        case 0x196u: return make_chip_info(NvidiaArch::Ada, chipset, rev, "ad106", "NVIDIA Ada AD106 (NVDisplay 4.2)");
        case 0x197u: return make_chip_info(NvidiaArch::Ada, chipset, rev, "ad107", "NVIDIA Ada AD107 (NVDisplay 4.2)");

        // Blackwell (RTX 50 / RTX PRO Blackwell Generation; note 0x1A0/0x1B0 B100/B200 datacenter excluded)
        case 0x1B2u: return make_chip_info(NvidiaArch::Blackwell, chipset, rev, "gb202", "NVIDIA Blackwell GB202 (NVDisplay 5.0)");
        case 0x1B3u: return make_chip_info(NvidiaArch::Blackwell, chipset, rev, "gb203", "NVIDIA Blackwell GB203 (NVDisplay 5.0)");
        case 0x1B5u: return make_chip_info(NvidiaArch::Blackwell, chipset, rev, "gb205", "NVIDIA Blackwell GB205 (NVDisplay 5.0)");
        case 0x1B6u: return make_chip_info(NvidiaArch::Blackwell, chipset, rev, "gb206", "NVIDIA Blackwell GB206 (NVDisplay 5.0)");
        case 0x1B7u: return make_chip_info(NvidiaArch::Blackwell, chipset, rev, "gb207", "NVIDIA Blackwell GB207 (NVDisplay 5.0)");
        default:
            break;
    }
    return {};
}

struct NvidiaPciExactEntry {
    u16 device_id;
    u16 chipset;
    StringRef fw_dir;
    StringRef name;
};

constexpr NvidiaPciExactEntry kNvidiaExactPciTable[] = {
    // Turing RTX 20 & GTX 16
    {0x1E02u, 0x162u, "tu102", "NVIDIA TITAN RTX (TU102)"},
    {0x1E04u, 0x162u, "tu102", "NVIDIA GeForce RTX 2080 Ti (TU102)"},
    {0x1E07u, 0x162u, "tu102", "NVIDIA GeForce RTX 2080 Ti (TU102)"},
    {0x1E81u, 0x164u, "tu104", "NVIDIA GeForce RTX 2080 SUPER (TU104)"},
    {0x1E82u, 0x164u, "tu104", "NVIDIA GeForce RTX 2080 (TU104)"},
    {0x1E84u, 0x164u, "tu104", "NVIDIA GeForce RTX 2070 SUPER (TU104)"},
    {0x1E87u, 0x164u, "tu104", "NVIDIA GeForce RTX 2080 (TU104)"},
    {0x1E89u, 0x164u, "tu104", "NVIDIA GeForce RTX 2060 (TU104)"},
    {0x1F02u, 0x166u, "tu106", "NVIDIA GeForce RTX 2070 (TU106)"},
    {0x1F03u, 0x166u, "tu106", "NVIDIA GeForce RTX 2060 12GB (TU106)"},
    {0x1F06u, 0x166u, "tu106", "NVIDIA GeForce RTX 2060 SUPER (TU106)"},
    {0x1F07u, 0x166u, "tu106", "NVIDIA GeForce RTX 2070 (TU106)"},
    {0x1F08u, 0x166u, "tu106", "NVIDIA GeForce RTX 2060 (TU106)"},
    {0x1F0Au, 0x166u, "tu106", "NVIDIA GeForce GTX 1650 (TU106)"},
    {0x1F82u, 0x167u, "tu117", "NVIDIA GeForce GTX 1650 (TU117)"},
    {0x2182u, 0x168u, "tu116", "NVIDIA GeForce GTX 1660 Ti (TU116)"},
    {0x2184u, 0x168u, "tu116", "NVIDIA GeForce GTX 1660 (TU116)"},
    {0x2187u, 0x168u, "tu116", "NVIDIA GeForce GTX 1650 SUPER (TU116)"},
    {0x21C4u, 0x168u, "tu116", "NVIDIA GeForce GTX 1660 SUPER (TU116)"},

    // Ampere RTX 30
    {0x2203u, 0x172u, "ga102", "NVIDIA GeForce RTX 3090 Ti (GA102)"},
    {0x2204u, 0x172u, "ga102", "NVIDIA GeForce RTX 3090 (GA102)"},
    {0x2206u, 0x172u, "ga102", "NVIDIA GeForce RTX 3080 (GA102)"},
    {0x2208u, 0x172u, "ga102", "NVIDIA GeForce RTX 3080 Ti (GA102)"},
    {0x220Au, 0x172u, "ga102", "NVIDIA GeForce RTX 3080 12GB (GA102)"},
    {0x2216u, 0x172u, "ga102", "NVIDIA GeForce RTX 3080 LHR (GA102)"},
    {0x2230u, 0x172u, "ga102", "NVIDIA RTX A6000 (GA102)"},
    {0x2414u, 0x173u, "ga103", "NVIDIA GeForce RTX 3060 Ti (GA103)"},
    {0x2420u, 0x173u, "ga103", "NVIDIA GeForce RTX 3080 Ti Laptop (GA103)"},
    {0x2482u, 0x174u, "ga104", "NVIDIA GeForce RTX 3070 Ti (GA104)"},
    {0x2484u, 0x174u, "ga104", "NVIDIA GeForce RTX 3070 (GA104)"},
    {0x2486u, 0x174u, "ga104", "NVIDIA GeForce RTX 3060 Ti (GA104)"},
    {0x2488u, 0x174u, "ga104", "NVIDIA GeForce RTX 3070 LHR (GA104)"},
    {0x2489u, 0x174u, "ga104", "NVIDIA GeForce RTX 3060 Ti LHR (GA104)"},
    {0x2503u, 0x176u, "ga106", "NVIDIA GeForce RTX 3060 (GA106)"},
    {0x2504u, 0x176u, "ga106", "NVIDIA GeForce RTX 3060 LHR (GA106)"},
    {0x2507u, 0x176u, "ga106", "NVIDIA GeForce RTX 3050 (GA106)"},
    {0x2520u, 0x176u, "ga106", "NVIDIA GeForce RTX 3060 Laptop (GA106)"},
    {0x2560u, 0x176u, "ga106", "NVIDIA GeForce RTX 3060 Laptop (GA106)"},
    {0x2582u, 0x177u, "ga107", "NVIDIA GeForce RTX 3050 8GB (GA107)"},
    {0x2584u, 0x177u, "ga107", "NVIDIA GeForce RTX 3050 6GB (GA107)"},
    {0x25A0u, 0x177u, "ga107", "NVIDIA GeForce RTX 3050 Ti Laptop (GA107)"},
    {0x25A2u, 0x177u, "ga107", "NVIDIA GeForce RTX 3050 Laptop (GA107)"},

    // Ada Lovelace RTX 40
    {0x2684u, 0x192u, "ad102", "NVIDIA GeForce RTX 4090 (AD102)"},
    {0x2685u, 0x192u, "ad102", "NVIDIA GeForce RTX 4090 D (AD102)"},
    {0x26B1u, 0x192u, "ad102", "NVIDIA RTX 6000 Ada (AD102)"},
    {0x2702u, 0x193u, "ad103", "NVIDIA GeForce RTX 4080 SUPER (AD103)"},
    {0x2704u, 0x193u, "ad103", "NVIDIA GeForce RTX 4080 (AD103)"},
    {0x2705u, 0x193u, "ad103", "NVIDIA GeForce RTX 4070 Ti SUPER (AD103)"},
    {0x2757u, 0x193u, "ad103", "NVIDIA GeForce RTX 4090 Laptop (AD103)"},
    {0x2782u, 0x194u, "ad104", "NVIDIA GeForce RTX 4070 Ti (AD104)"},
    {0x2783u, 0x194u, "ad104", "NVIDIA GeForce RTX 4070 SUPER (AD104)"},
    {0x2786u, 0x194u, "ad104", "NVIDIA GeForce RTX 4070 (AD104)"},
    {0x27A0u, 0x194u, "ad104", "NVIDIA GeForce RTX 4080 Laptop (AD104)"},
    {0x2803u, 0x196u, "ad106", "NVIDIA GeForce RTX 4060 Ti 8GB (AD106)"},
    {0x2805u, 0x196u, "ad106", "NVIDIA GeForce RTX 4060 Ti 16GB (AD106)"},
    {0x2820u, 0x196u, "ad106", "NVIDIA GeForce RTX 4070 Laptop (AD106)"},
    {0x2860u, 0x196u, "ad106", "NVIDIA GeForce RTX 4070 Laptop (AD106)"},
    {0x2882u, 0x197u, "ad107", "NVIDIA GeForce RTX 4060 (AD107)"},
    {0x28A0u, 0x197u, "ad107", "NVIDIA GeForce RTX 4060 Laptop (AD107)"},
    {0x28A1u, 0x197u, "ad107", "NVIDIA GeForce RTX 4050 Laptop (AD107)"},
    {0x28E0u, 0x197u, "ad107", "NVIDIA GeForce RTX 4060 Laptop (AD107)"},
    {0x28E1u, 0x197u, "ad107", "NVIDIA GeForce RTX 4050 Laptop (AD107)"},

    // Blackwell RTX 50
    {0x2B85u, 0x1B2u, "gb202", "NVIDIA GeForce RTX 5090 (GB202)"},
    {0x2B87u, 0x1B2u, "gb202", "NVIDIA GeForce RTX 5090 D (GB202)"},
    {0x2BB1u, 0x1B2u, "gb202", "NVIDIA RTX PRO 6000 Blackwell (GB202)"},
    {0x2C02u, 0x1B3u, "gb203", "NVIDIA GeForce RTX 5080 (GB203)"},
    {0x2C05u, 0x1B3u, "gb203", "NVIDIA GeForce RTX 5070 Ti (GB203)"},
    {0x2C18u, 0x1B3u, "gb203", "NVIDIA GeForce RTX 5090 Laptop (GB203)"},
    {0x2C19u, 0x1B3u, "gb203", "NVIDIA GeForce RTX 5080 Laptop (GB203)"},
    {0x2C58u, 0x1B3u, "gb203", "NVIDIA GeForce RTX 5090 Laptop (GB203)"},
    {0x2C59u, 0x1B3u, "gb203", "NVIDIA GeForce RTX 5080 Laptop (GB203)"},
    {0x2D04u, 0x1B5u, "gb205", "NVIDIA GeForce RTX 5070 (GB205)"},
    {0x2F04u, 0x1B5u, "gb205", "NVIDIA GeForce RTX 5070 (GB205)"},
    {0x2D18u, 0x1B5u, "gb205", "NVIDIA GeForce RTX 5070 Ti Laptop (GB205)"},
    {0x2D58u, 0x1B5u, "gb205", "NVIDIA GeForce RTX 5070 Ti Laptop (GB205)"},
    {0x2D83u, 0x1B6u, "gb206", "NVIDIA GeForce RTX 5060 Ti (GB206)"},
    {0x2D84u, 0x1B6u, "gb206", "NVIDIA GeForce RTX 5060 (GB206)"},
    {0x2D98u, 0x1B6u, "gb206", "NVIDIA GeForce RTX 5070 Laptop (GB206)"},
    {0x2DD8u, 0x1B6u, "gb206", "NVIDIA GeForce RTX 5060 Laptop (GB206)"},
    {0x2E18u, 0x1B7u, "gb207", "NVIDIA GeForce RTX 5050 Laptop (GB207)"},
};

[[nodiscard]] constexpr NvidiaArch arch_for_chipset_code(u16 chipset) noexcept {
    const u16 top = as<u16>(chipset & 0x3F0u);
    if (top == 0x160u) return NvidiaArch::Turing;
    if (top == 0x170u) return NvidiaArch::Ampere;
    if (top == 0x190u) return NvidiaArch::Ada;
    if (top == 0x1B0u) return NvidiaArch::Blackwell;
    return NvidiaArch::Unknown;
}

} // namespace

Optional<NvidiaChipInfo> parse_nvidia_pmc_boot0(u32 boot0) noexcept {
    if (boot0 == 0u || boot0 == 0xFFFFFFFFu || (boot0 & 0x1F000000u) == 0u) {
        return {};
    }
    const u16 chipset = as<u16>((boot0 >> 20) & 0x1FFu);
    const u8 rev = as<u8>(boot0 & 0xFFu);
    return info_from_chipset(chipset, rev);
}

Optional<NvidiaChipInfo> parse_nvidia_pmc_boot(u32 boot0, u32 boot42) noexcept {
    if (const auto legacy = parse_nvidia_pmc_boot0(boot0); legacy.has_value()) {
        return legacy;
    }
    if (boot42 == 0u || boot42 == 0xFFFFFFFFu) {
        return {};
    }
    // NV_PMC_BOOT_42 (`BAR0 + 0x000A00`): [29:20] = 10-bit CHIP_ID (ARCH[29:24] | IMPL[23:20]),
    // [19:12] = MAJOR_REVISION[19:16] | MINOR_REVISION[15:12].
    const u16 chipset42 = as<u16>((boot42 >> 20) & 0x3FFu);
    const u8 rev42 = as<u8>((boot42 >> 12) & 0xFFu);
    return info_from_chipset(chipset42, rev42);
}

Optional<NvidiaChipInfo> classify_nvidia_gpu_pci_id(u16 vendor_id, u16 device_id) noexcept {
    if (vendor_id != kNvidiaPciVendorId) {
        return {};
    }

    for (usize i = 0u; i < sizeof(kNvidiaExactPciTable) / sizeof(kNvidiaExactPciTable[0]); ++i) {
        const auto& e = kNvidiaExactPciTable[i];
        if (e.device_id == device_id) {
            return make_chip_info(arch_for_chipset_code(e.chipset), e.chipset, 0u, e.fw_dir, e.name);
        }
    }

    // Die-range classification across desktop, mobile, Max-Q, and workstation SKUs.
    if (device_id >= 0x1E00u && device_id <= 0x1E3Fu) return info_from_chipset(0x162u, 0u); // TU102
    if (device_id >= 0x1E80u && device_id <= 0x1EFFu) return info_from_chipset(0x164u, 0u); // TU104
    if (device_id >= 0x1F00u && device_id <= 0x1F7Fu) return info_from_chipset(0x166u, 0u); // TU106
    if (device_id >= 0x1F80u && device_id <= 0x1FFFu) return info_from_chipset(0x167u, 0u); // TU117
    if (device_id >= 0x2180u && device_id <= 0x21FFu) return info_from_chipset(0x168u, 0u); // TU116

    // Ampere (0x2080..0x20FF GA100 compute-only excluded)
    if (device_id >= 0x2200u && device_id <= 0x224Fu) return info_from_chipset(0x172u, 0u); // GA102
    if ((device_id >= 0x2410u && device_id <= 0x242Fu) ||
        (device_id >= 0x2460u && device_id <= 0x246Fu)) {
        return info_from_chipset(0x173u, 0u); // GA103
    }
    if (device_id >= 0x2480u && device_id <= 0x24FFu) return info_from_chipset(0x174u, 0u); // GA104
    if (device_id >= 0x2500u && device_id <= 0x257Fu) return info_from_chipset(0x176u, 0u); // GA106
    if (device_id >= 0x2580u && device_id <= 0x25FFu) return info_from_chipset(0x177u, 0u); // GA107

    // Ada Lovelace
    if (device_id >= 0x2680u && device_id <= 0x26BFu) return info_from_chipset(0x192u, 0u); // AD102
    if (device_id >= 0x2700u && device_id <= 0x277Fu) return info_from_chipset(0x193u, 0u); // AD103
    if (device_id >= 0x2780u && device_id <= 0x27FFu) return info_from_chipset(0x194u, 0u); // AD104
    if (device_id >= 0x2800u && device_id <= 0x287Fu) return info_from_chipset(0x196u, 0u); // AD106
    if (device_id >= 0x2880u && device_id <= 0x28FFu) return info_from_chipset(0x197u, 0u); // AD107

    // Blackwell (0x2900..0x29FF B100/B200 datacenter compute-only excluded)
    if (device_id >= 0x2B80u && device_id <= 0x2BFFu) return info_from_chipset(0x1B2u, 0u); // GB202
    if (device_id >= 0x2C00u && device_id <= 0x2C7Fu) return info_from_chipset(0x1B3u, 0u); // GB203
    if ((device_id >= 0x2D00u && device_id <= 0x2D7Fu) ||
        (device_id >= 0x2F00u && device_id <= 0x2F7Fu)) {
        return info_from_chipset(0x1B5u, 0u); // GB205
    }
    if (device_id >= 0x2D80u && device_id <= 0x2DFFu) return info_from_chipset(0x1B6u, 0u); // GB206
    if (device_id >= 0x2E00u && device_id <= 0x2EFFu) return info_from_chipset(0x1B7u, 0u); // GB207

    return {};
}

u64 query_nvidia_vram_bytes(const GpuMmioIo& bar0, NvidiaArch arch) noexcept {
    if (arch == NvidiaArch::Turing) {
        const u32 data = bar0.read32(kRegTuringFbRamCfg);
        if (data == 0u || data == 0xFFFFFFFFu) return 0u;
        const u32 lmag = (data >> 4) & 0x3Fu;
        const u32 lsca = data & 0x0Fu;
        if (lmag == 0u || lsca > 20u) return 0u;
        const u64 bytes = as<u64>(lmag) << (lsca + 20u);
        if ((data & 0x40000000u) != 0u) {
            return (bytes / 16ULL) * 15ULL;
        }
        return bytes;
    }
    if (arch == NvidiaArch::Ampere || arch == NvidiaArch::Ada || arch == NvidiaArch::Blackwell) {
        const u32 mib = bar0.read32(kRegAmpereFbSizeMib);
        if (mib == 0u || mib == 0xFFFFFFFFu) return 0u;
        return as<u64>(mib) << 20;
    }
    return 0u;
}

} // namespace cmdeck
