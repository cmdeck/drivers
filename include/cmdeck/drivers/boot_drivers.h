#pragma once
#include "cmdeck/abi/prelude.h"

namespace cmdeck::drivers {

// Registers boot-minimum builtin drivers (PS/2, xHCI+USB-HID/MSC/Net, wired NICs,
// VirtIO-Blk, VirtIO-GPU/VirGL, NVMe/AHCI/SDHCI read-only discovery) into global_driver_registry().
void register_boot_drivers() noexcept;

} // namespace cmdeck::drivers
