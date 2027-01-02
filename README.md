# cmdeck/drivers

Built-in and dynamically loadable signed `*.drv` hardware drivers for the **cmdeck** minimal bare-metal OS, communicating with [`cmdeck/kernel`](https://github.com/cmdeck/kernel) exclusively through `CMDECK_ABI`.

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Driver Families

- **USB & SuperSpeed Mass Storage**: `xHCI` host controllers (Intel PCH, AMD FCH, QEMU), hub enumeration, **USB-MSC Bulk-Only Transport (BOT)** with UASP skip and real-NAND retry recovery, USB HID keyboard/pointer, USB Audio (UAC 1.0/2.0), and USB Ethernet (`CDC-NCM`, `RTL8153`).
- **Storage**: `NVMe`, **Intel `VMD-NVMe`** (`VmdPciDomain`), multi-port SATA `AHCI`, PCI `SDHCI`, and PCI/FDT `VirtIO-Blk`.
- **Input**: PS/2 keyboard/mouse and DesignWare `I2C-HID` precision touchpads (Intel LPSS PCI and `AuthenticAMD`-guarded AMD FCH MMIO with ACPI hints).
- **Networking**: Intel `e1000` / `e1000e` / `igc`, Realtek `r8168` / `r8125`, and PCI/FDT `VirtIO-Net` with hotplug support.
- **Display & 3D GPUs**: `VirtIO-GPU` (+ `VirGL` GLES3), Intel Gen9–Gen12 Xe (+ GuC firmware), AMD DCE/DCN, NVIDIA `NVDisplay` (Turing / Ampere / Ada / Blackwell), Raspberry Pi `HVS` / `V3D`, and Rockchip `VOP2` / ARM `Mali` (+ CSF firmware).
- **Multi-Process GPU Compute**: NVIDIA Compute & Async DMA (`Turing` `SM75`, `Ampere` `SM86`, `Ada` `SM89`, `Blackwell` `SM120` — `GSP-RM` RISC-V `Radix3`/`VRPC`, per-context 49-bit `NvidiaMmu49` with `2 MiB` Huge PTEs, non-privileged `GPFIFO` + `QMD` + `Copy Engine`, 128-bit `SASS` compiler & `NativeIsa` `SGEMM/DGEMM/FFT/dp4a` kernels, zero-copy cross-process buffer sharing, cooperative `Reclaimable` VRAM eviction, and isolated Per-Context `TSG` TDR).
- **Audio**: Intel/AMD/NVIDIA HD Audio (CORB/RIRB + cyclic BDL DMA, Realtek ALC / HDMI / Generic codecs) and USB Audio HAL adapter.
- **Loadable Drivers (`*.drv`)**: Includes `diag.drv` and `nvidia_compute.drv` ELF64 driver modules signed with Ed25519 (`DRVSIG01`) via `cmdeck_sign`.

## License

BSD Zero Clause License (`0BSD`). See [LICENSE](LICENSE) for details.
