#include "cmdeck/drivers/nvidia_display.h"

namespace cmdeck {
using namespace keel;

namespace {

constexpr usize kRegTuringFbRamCfg = 0x100CE0u; // GP102/TU102 vidmem size encoding
constexpr usize kRegAmpereFbSizeMib = 0x1183A4u; // GA102/AD102 vidmem size in MiB

[[nodiscard]] constexpr NvidiaChipInfo make_chip_info(NvidiaArch arch,
                                                      u16 chipset,
                                                      u8 revision,
                                                      StringRef fw_dir,
                                                      StringRef name) noexcept {
    NvidiaChipInfo info{};
    info.arch = arch;
    info.chipset = chipset;
    info.revision = revision;
    info.needs_gsp_for_3d = true;
    info.firmware_dir = fw_dir;
    info.name = name;
    switch (arch) {
        case NvidiaArch::Turing:
            info.core_class = 0xC57Du;
            info.window_class = 0xC57Eu;
            info.cursor_class = 0xC57Au;
            break;
        case NvidiaArch::Ampere:
            info.core_class = 0xC67Du;
            info.window_class = 0xC67Eu;
            info.cursor_class = 0xC67Au;
            break;
        case NvidiaArch::Ada:
            info.core_class = 0xC77Du;
            info.window_class = 0xC67Eu;
            info.cursor_class = 0xC67Au;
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

        // Ampere (RTX 30 / RTX A-series; note 0x170 = GA100 is headless compute-only and excluded)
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
};

[[nodiscard]] constexpr NvidiaArch arch_for_chipset_code(u16 chipset) noexcept {
    const u16 top = as<u16>(chipset & 0x1F0u);
    if (top == 0x160u) return NvidiaArch::Turing;
    if (top == 0x170u) return NvidiaArch::Ampere;
    if (top == 0x190u) return NvidiaArch::Ada;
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
    if (arch == NvidiaArch::Ampere || arch == NvidiaArch::Ada) {
        const u32 mib = bar0.read32(kRegAmpereFbSizeMib);
        if (mib == 0u || mib == 0xFFFFFFFFu) return 0u;
        return as<u64>(mib) << 20;
    }
    return 0u;
}

} // namespace cmdeck
