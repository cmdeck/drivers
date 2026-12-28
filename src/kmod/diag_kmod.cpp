#include "cmdeck/abi/driver_abi.h"
#include "cmdeck/abi/prelude.h"

namespace {

keel::u32 g_init_calls = 0u;

CMDECK_ABI keel::i32 diag_probe(const cmdeck::CmdeckKernelApi* api) noexcept {
    ++g_init_calls;
    if (!api || api->abi_version != cmdeck::kCmdeckDriverAbiVersion) {
        return -1;
    }
    if (api->log_write) {
        static constexpr char kMsg[] = "[CMDECK-KMOD] diag.kmod initialized via CMDECK_ABI!\n";
        api->log_write(kMsg, sizeof(kMsg) - 1u);
    }
    if (api->register_service) {
        keel::discard(api->register_service("diag.kmod.version", reinterpret_cast<void*>(keel::usize{1u})));
    }
    return 0;
}

CMDECK_ABI void diag_remove(const cmdeck::CmdeckKernelApi* api) noexcept {
    if (api && api->log_write) {
        static constexpr char kMsg[] = "[CMDECK-KMOD] diag.kmod unloaded cleanly.\n";
        api->log_write(kMsg, sizeof(kMsg) - 1u);
    }
}

} // namespace

CMDECK_DRIVER(diag_kmod, cmdeck::DriverClass::Misc, 900u, "diag_kmod", diag_probe, diag_remove)
