#include "cmdeck/abi/driver_abi.h"
#include "cmdeck/abi/prelude.h"

namespace {

// Matches `CmdeckNvidiaComputeCtlService` POD layout across `CMDECK_ABI` without pulling host headers into `-fPIC` `.drv`.
struct DrvNvidiaComputeCtlService {
    keel::u32 abi_version;
    keel::u32 struct_size;
    keel::i32 (CMDECK_ABI *rescan_and_bind)(const cmdeck::CmdeckKernelApi* api) noexcept;
    keel::u32 (CMDECK_ABI *active_adapter_count)() noexcept;
};

CMDECK_ABI keel::i32 nvidia_compute_drv_probe(const cmdeck::CmdeckKernelApi* api) noexcept {
    if (!api || api->abi_version != cmdeck::kCmdeckDriverAbiVersion) {
        return -1;
    }

    keel::u32 active = 0u;
    if (api->query_service) {
        auto* ctl = static_cast<const DrvNvidiaComputeCtlService*>(
            api->query_service("gpu.compute.nvidia.ctl"));
        if (ctl && ctl->abi_version == 1u && ctl->rescan_and_bind) {
            keel::discard(ctl->rescan_and_bind(api));
            if (ctl->active_adapter_count) {
                active = ctl->active_adapter_count();
            }
        }
    }

    if (api->register_service) {
        keel::discard(api->register_service("nvidia_compute.drv.active_count",
                                            reinterpret_cast<void*>(keel::as<keel::usize>(active))));
    }
    if (api->log_write) {
        static constexpr char kMsg[] =
            "[CMDECK-DRV] nvidia_compute.drv bound via CMDECK_ABI (Turing/Ampere/Ada/Blackwell)\n";
        api->log_write(kMsg, sizeof(kMsg) - 1u);
    }
    return 0;
}

CMDECK_ABI void nvidia_compute_drv_remove(const cmdeck::CmdeckKernelApi* api) noexcept {
    if (api && api->log_write) {
        static constexpr char kMsg[] = "[CMDECK-DRV] nvidia_compute.drv unloaded cleanly.\n";
        api->log_write(kMsg, sizeof(kMsg) - 1u);
    }
}

} // namespace

CMDECK_DRIVER(nvidia_compute_drv,
              cmdeck::DriverClass::Gpu3d,
              75u,
              "nvidia_compute_drv",
              nvidia_compute_drv_probe,
              nvidia_compute_drv_remove)
