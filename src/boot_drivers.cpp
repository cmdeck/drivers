#include "cmdeck/drivers/boot_drivers.h"

#if defined(KEEL_FREESTANDING)

#include "cmdeck/abi/driver_abi.h"
#include "cmdeck/drivers/amd_display.h"
#include "cmdeck/drivers/hda_audio.h"
#include "cmdeck/drivers/i2c_hid.h"
#include "cmdeck/drivers/intel_gpu.h"
#include "cmdeck/drivers/nic_drivers.h"
#include "cmdeck/drivers/nvidia_compute.h"
#include "cmdeck/drivers/nvidia_display.h"
#include "cmdeck/drivers/nvme.h"
#include "cmdeck/drivers/ps2_kbd.h"
#include "cmdeck/drivers/rockchip_mali_gpu.h"
#include "cmdeck/drivers/rpi_gpu.h"
#include "cmdeck/drivers/storage_drivers.h"
#include "cmdeck/drivers/usb.h"
#include "cmdeck/drivers/usb_audio.h"
#include "cmdeck/drivers/usb_audio_adapter.h"
#include "cmdeck/drivers/usb_hid.h"
#include "cmdeck/drivers/usb_msc.h"
#include "cmdeck/drivers/usb_net.h"
#include "cmdeck/drivers/virgl_gles3.h"
#include "cmdeck/drivers/virtio_blk.h"
#include "cmdeck/drivers/virtio_gpu.h"
#include "cmdeck/drivers/virtio_net.h"
#include "cmdeck/drivers/xhci.h"
#include "cmdeck/kernel/acpi.h"
#include "cmdeck/kernel/arch.h"
#include "cmdeck/kernel/cpu.h"
#include "cmdeck/kernel/device_manager.h"
#include "cmdeck/kernel/driver_registry.h"
#include "cmdeck/kernel/fdt.h"
#include "cmdeck/kernel/gpu_compute_hal.h"
#include "cmdeck/kernel/input_hal.h"
#include "cmdeck/kernel/smp.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/sync.h"

namespace cmdeck::drivers {

namespace {

constexpr usize kMaxXhciSlots = 4u;
constexpr usize kMaxKbdPerBus = 4u;
constexpr usize kMaxPtrPerBus = 4u;
constexpr usize kMaxVmdDomains = 4u;

#if defined(__x86_64__)
[[nodiscard]] bool is_authentic_amd_x86() noexcept {
    u32 eax = 0u;
    u32 ebx = 0u;
    u32 ecx = 0u;
    u32 edx = 0u;
    asm volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0u), "c"(0u));
    return ebx == 0x68747541u && edx == 0x69746E65u && ecx == 0x444D4163u; // "AuthenticAMD"
}
#endif

struct XhciSlotState {
    bool active = false;
    mutable Mutex bus_mu{};
    XhciController xhci{};
    UsbBus bus{};
    StaticArray<UsbHidKeyboard, kMaxKbdPerBus> keyboards{};
    StaticArray<UsbHidPointer, kMaxPtrPerBus> pointers{};
    StaticArray<u8, UsbBus::kMaxDevices> msc_bound_slots{};
    usize msc_bound_count = 0u;
};

struct BootDriverRuntime final : public KeyboardSource, public PointerSource {
    Ps2Keyboard ps2_kbd{};
    Ps2Mouse ps2_mouse{};
    StaticArray<XhciSlotState, kMaxXhciSlots> xhci_slots{};
    StaticArray<UniquePtr<DwI2cController>, 4> i2c_buses{};
    StaticArray<UniquePtr<I2cHidTouchpad>, 2> touchpads{};
    usize touchpad_count = 0u;
    StaticArray<UniquePtr<VmdPciDomain>, kMaxVmdDomains> vmd_domains{};
    usize vmd_count = 0u;
    VirtioGpuDevice vgpu{};
    UniquePtr<VirglGlEs3Context> virgl_ctx{};
    UniquePtr<IntelGpuDevice> intel_gpu{};
    UniquePtr<IntelGlEs3Context> intel_ctx{};
    UniquePtr<AmdDisplayDevice> amd_gpu{};
    UniquePtr<NvidiaDisplayDevice> nvidia_gpu{};
    StaticArray<UniquePtr<NvidiaComputeDevice>, 4> nvidia_compute_gpus{};
    StaticArray<PcieBdf, 4> nvidia_compute_bdfs{};
    usize nvidia_compute_count = 0u;
    UniquePtr<VcMailbox> rpi_mbox{};
    UniquePtr<RpiHvsDisplayDevice> rpi_hvs{};
    UniquePtr<V3dDevice> rpi_v3d{};
    UniquePtr<V3dGlEs3Context> v3d_ctx{};
    UniquePtr<RkVop2DisplayDevice> rk_vop2{};
    UniquePtr<MaliDevice> mali_gpu{};
    UniquePtr<MaliGlEs3Context> mali_ctx{};
    DeviceManager* dm = nullptr;

    usize collect_active_usb_buses(MutArrayRef<UsbBus*> out) noexcept {
        usize cnt = 0u;
        for (usize bi = 0u; bi < kMaxXhciSlots && cnt < out.size(); ++bi) {
            if (xhci_slots[bi].active) {
                out[cnt++] = &xhci_slots[bi].bus;
            }
        }
        return cnt;
    }

    void attach_hid_for_slot(PageBitmapAllocator& pages, XhciSlotState& slot) noexcept {
        if (!slot.active) return;
        const auto devs = slot.bus.devices();
        for (usize d = 0u; d < devs.size(); ++d) {
            const UsbDeviceRecord& dev = devs[d];
            if (dev.slot_id == 0u) continue;
            for (usize ai = 0u; ai < dev.active_config.alt_count; ++ai) {
                const UsbInterfaceAltInfo& iface = dev.active_config.alts[ai];
                if (iface.class_code != 0x03u || iface.alt_setting != 0u) continue;
                if (iface.find_endpoint(UsbEndpointType::Interrupt, true) == nullptr) continue;

                bool kbd_already = false;
                bool kbd_has_ptr = false;
                usize kbd_free = kInvalidIndex;
                for (usize k = 0u; k < kMaxKbdPerBus; ++k) {
                    if (slot.keyboards[k].is_initialized() &&
                        slot.keyboards[k].slot_id() == dev.slot_id &&
                        slot.keyboards[k].iface_num() == iface.iface_num) {
                        kbd_already = true;
                        if (slot.keyboards[k].has_companion_pointer()) kbd_has_ptr = true;
                    }
                    if (!slot.keyboards[k].is_initialized() && kbd_free == kInvalidIndex) kbd_free = k;
                }
                bool ptr_already = kbd_has_ptr;
                usize ptr_free = kInvalidIndex;
                for (usize p = 0u; p < kMaxPtrPerBus; ++p) {
                    if (slot.pointers[p].is_initialized() &&
                        slot.pointers[p].slot_id() == dev.slot_id &&
                        slot.pointers[p].iface_num() == iface.iface_num) {
                        ptr_already = true;
                    }
                    if (!slot.pointers[p].is_initialized() && ptr_free == kInvalidIndex) ptr_free = p;
                }
                if (kbd_already && ptr_already) continue;

                HidReportLayout layout{};
                const bool parsed = fetch_hid_report_descriptor(
                    slot.xhci, dev.slot_id, iface.iface_num, iface.hid_report_desc_len, layout);
                const bool want_kbd = parsed ? layout.has_keyboard : (iface.protocol == 0x01u);
                const bool want_ptr = parsed ? layout.has_pointer : (iface.protocol == 0x02u);

                bool kbd_attached = kbd_already;
                if (want_kbd && !kbd_already && kbd_free != kInvalidIndex) {
                    if (slot.keyboards[kbd_free].init(
                            pages, slot.xhci, dev, &iface, parsed ? &layout : nullptr).is_ok()) {
                        kbd_attached = true;
                    }
                }
                if (want_ptr && !(want_kbd && kbd_attached) && !ptr_already && ptr_free != kInvalidIndex) {
                    keel::discard(slot.pointers[ptr_free].init(
                        pages, slot.xhci, dev, &iface, parsed ? &layout : nullptr));
                }
            }
        }
    }

    void detach_hid_for_slot(XhciSlotState& slot) noexcept {
        for (usize k = 0u; k < kMaxKbdPerBus; ++k) {
            if (!slot.keyboards[k].is_initialized()) continue;
            if (!slot.bus.find_by_slot(slot.keyboards[k].slot_id())) {
                slot.keyboards[k].shutdown();
            }
        }
        for (usize p = 0u; p < kMaxPtrPerBus; ++p) {
            if (!slot.pointers[p].is_initialized()) continue;
            if (!slot.bus.find_by_slot(slot.pointers[p].slot_id())) {
                slot.pointers[p].shutdown();
            }
        }
    }

    usize attach_msc_for_slot(XhciSlotState& slot) noexcept {
        if (!slot.active) return 0u;
        usize keep = 0u;
        for (usize i = 0u; i < slot.msc_bound_count; ++i) {
            const u8 sid = slot.msc_bound_slots[i];
            if (sid != 0u && slot.bus.find_by_slot(sid) != nullptr) {
                slot.msc_bound_slots[keep++] = sid;
            }
        }
        slot.msc_bound_count = keep;

        usize attached = 0u;
        const auto devs = slot.bus.devices();
        for (usize di = 0u; di < devs.size(); ++di) {
            const UsbDeviceRecord& udev = devs[di];
            if (udev.slot_id == 0u) continue;
            bool already = false;
            for (usize i = 0u; i < slot.msc_bound_count; ++i) {
                if (slot.msc_bound_slots[i] == udev.slot_id) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            const UsbInterfaceAltInfo* bot_alt = udev.active_config.find_class_alt(0x08u, kNullOpt, u8{0x50u});
            if (!bot_alt) {
                if (udev.active_config.find_class_alt(0x08u) != nullptr) {
                    keel::println("[CMDECK-USB-MSC] slot={} {:04x}:{:04x} skipped (no BOT 0x50 alt)",
                                  udev.slot_id, udev.dev_desc.vendor_id, udev.dev_desc.product_id);
                    if (slot.msc_bound_count < slot.msc_bound_slots.size()) {
                        slot.msc_bound_slots[slot.msc_bound_count++] = udev.slot_id;
                    }
                }
                continue;
            }
            // Track slot immediately so a failing/timed-out stick is probed only once per plug-in.
            if (slot.msc_bound_count < slot.msc_bound_slots.size()) {
                slot.msc_bound_slots[slot.msc_bound_count++] = udev.slot_id;
            }
            auto msc = make_unique<UsbMscDevice>();
            if (msc && msc->init(slot.bus, udev).is_ok()) {
                if (dm) {
                    dm->register_block_device(keel::move(msc), "USB-MSC");
                }
                ++attached;
            }
        }
        return attached;
    }

    bool poll_ps2_key(Ps2KeyEvent& out) noexcept override {
        return ps2_kbd.is_present() && ps2_kbd.poll_event(out);
    }

    usize poll_usb_keys(MutArrayRef<UsbKeyEvent> out) noexcept override {
        usize written = 0u;
        for (usize bi = 0u; bi < kMaxXhciSlots && written < out.size(); ++bi) {
            if (!xhci_slots[bi].active) continue;
            LockGuard<Mutex> lk(xhci_slots[bi].bus_mu);
            for (usize k = 0u; k < kMaxKbdPerBus && written < out.size(); ++k) {
                if (!xhci_slots[bi].keyboards[k].is_initialized()) continue;
                written += xhci_slots[bi].keyboards[k].poll(
                    MutArrayRef<UsbKeyEvent>(out.data() + written, out.size() - written));
            }
        }
        return written;
    }

    usize poll_pointers(MutArrayRef<UsbPointerEvent> out) noexcept override {
        usize written = 0u;
        for (usize bi = 0u; bi < kMaxXhciSlots && written < out.size(); ++bi) {
            if (!xhci_slots[bi].active) continue;
            LockGuard<Mutex> lk(xhci_slots[bi].bus_mu);
            for (usize k = 0u; k < kMaxKbdPerBus && written < out.size(); ++k) {
                if (!xhci_slots[bi].keyboards[k].has_companion_pointer()) continue;
                while (written < out.size()) {
                    const auto ev = xhci_slots[bi].keyboards[k].pop_companion_pointer();
                    if (!ev.has_value()) break;
                    out[written++] = ev.value();
                }
            }
            for (usize p = 0u; p < kMaxPtrPerBus && written < out.size(); ++p) {
                if (!xhci_slots[bi].pointers[p].is_initialized()) continue;
                while (written < out.size()) {
                    const auto ev = xhci_slots[bi].pointers[p].poll();
                    if (!ev.has_value()) break;
                    out[written++] = ev.value();
                }
            }
        }
        while (written < out.size()) {
            Ps2MouseEvent mev{};
            if (!ps2_mouse.poll_event(mev)) break;
            UsbPointerEvent ev{};
            ev.buttons = mev.buttons;
            ev.dx = mev.dx;
            ev.dy = mev.dy;
            ev.wheel = mev.wheel;
            out[written++] = ev;
        }
        for (usize t = 0u; t < touchpad_count && written < out.size(); ++t) {
            if (!touchpads[t]) continue;
            UsbPointerEvent ev{};
            if (touchpads[t]->poll(ev)) out[written++] = ev;
        }
        return written;
    }
};

BootDriverRuntime& runtime() noexcept {
    static BootDriverRuntime g_rt{};
    return g_rt;
}

HotplugSummary hotplug_poll_trampoline(void* ctx, PageBitmapAllocator& pages) noexcept {
    auto* rt = static_cast<BootDriverRuntime*>(ctx);
    HotplugSummary total{};
    if (!rt) return total;
    usize total_new_msc = 0u;
    for (usize i = 0u; i < kMaxXhciSlots; ++i) {
        if (!rt->xhci_slots[i].active) continue;
        LockGuard<Mutex> lk(rt->xhci_slots[i].bus_mu);
        const auto s = rt->xhci_slots[i].bus.poll_hotplug(pages);
        total.added += s.added;
        total.removed += s.removed;
        if (s.removed > 0u) rt->detach_hid_for_slot(rt->xhci_slots[i]);
        if (s.added > 0u) rt->attach_hid_for_slot(pages, rt->xhci_slots[i]);
        if (s.added > 0u || s.removed > 0u) {
            total_new_msc += rt->attach_msc_for_slot(rt->xhci_slots[i]);
            if (usb_audio_is_bus_attached()) {
                keel::discard(usb_audio_sync_bus(pages, rt->xhci_slots[i].bus));
            }
        }
    }
    if (total_new_msc > 0u && rt->dm) {
        rt->dm->on_hotplug_storage_added();
    }
    return total;
}

bool net_hotplug_trampoline(void* ctx, u32 dhcp_timeout_ms) noexcept {
    keel::discard(dhcp_timeout_ms);
    auto* rt = static_cast<BootDriverRuntime*>(ctx);
    if (!rt || !rt->dm || !rt->dm->pages()) return false;
    StaticArray<UsbBus*, kMaxXhciSlots> usb_buses{};
    const usize usb_bus_count = rt->collect_active_usb_buses(usb_buses.as_mut_ref());
    auto nic = probe_best_nic(
        *rt->dm->pages(),
        rt->dm->is_pcie_ready() ? &rt->dm->pcie_bus() : nullptr,
        ArrayRef<UsbBus*>(usb_buses.data(), usb_bus_count),
        rt->dm->fdt_summary()
    );
    if (!nic || !nic->is_link_up()) return false;
    const StringRef dname = nic->driver_name();
    keel::println("[CMDECK] NIC hotplug bound: {}", dname);
    rt->dm->register_nic(keel::move(nic), dname);
    return true;
}

usize usb_telemetry_trampoline(void* ctx, MutArrayRef<UsbDeviceTelemetry> out, u64& out_irqs) noexcept {
    auto* rt = static_cast<BootDriverRuntime*>(ctx);
    out_irqs = 0u;
    if (!rt) return 0u;
    usize written = 0u;
    for (usize bi = 0u; bi < kMaxXhciSlots; ++bi) {
        if (!rt->xhci_slots[bi].active) continue;
        LockGuard<Mutex> lk(rt->xhci_slots[bi].bus_mu);
        out_irqs += rt->xhci_slots[bi].xhci.irq_count();
        const auto devs = rt->xhci_slots[bi].bus.devices();
        for (usize d = 0u; d < devs.size() && written < out.size(); ++d) {
            const UsbDeviceRecord& r = devs[d];
            UsbDeviceTelemetry& t = out[written++];
            t.bus_id = as<u8>(bi);
            t.slot_id = r.slot_id;
            t.root_port = r.root_port;
            t.speed = to_underlying(r.speed);
            t.vendor_id = r.dev_desc.vendor_id;
            t.product_id = r.dev_desc.product_id;
            t.dev_class = r.dev_desc.dev_class;
            t.manufacturer.assign(r.manufacturer.as_ref());
            t.product.assign(r.product.as_ref());
        }
    }
    return written;
}

usize touchpad_count_trampoline(void* ctx) noexcept {
    auto* rt = static_cast<BootDriverRuntime*>(ctx);
    return rt ? rt->touchpad_count : 0u;
}

Error native_gles3_ensure_trampoline(void* ctx, u32 ctx_id) noexcept {
    auto* rt = static_cast<BootDriverRuntime*>(ctx);
    if (!rt || !rt->dm || !rt->dm->pages()) return Error{ErrorCode::NotSupported, 0};

    if (rt->vgpu.is_initialized() && rt->vgpu.has_virgl()) {
        if (rt->virgl_ctx && rt->virgl_ctx->gles_is_initialized()) return Error::ok();
        auto vctx = make_unique<VirglGlEs3Context>();
        if (!vctx) return Error{ErrorCode::OutOfRange, 0};
        const Error e = vctx->init(*rt->dm->pages(), rt->vgpu, ctx_id);
        if (e.is_err()) return e;
        rt->dm->register_gles3_driver(vctx.get(), vctx->backend_name());
        rt->virgl_ctx = keel::move(vctx);
        return Error::ok();
    }
    if (rt->intel_gpu && rt->intel_gpu->is_initialized() && rt->intel_gpu->has_3d_engine()) {
        if (rt->intel_ctx && rt->intel_ctx->gles_is_initialized()) return Error::ok();
        auto ictx = make_unique<IntelGlEs3Context>();
        if (!ictx) return Error{ErrorCode::OutOfRange, 0};
        const Error e = ictx->init(*rt->dm->pages(), *rt->intel_gpu);
        if (e.is_err()) return e;
        rt->dm->register_gles3_driver(ictx.get(), ictx->backend_name());
        rt->intel_ctx = keel::move(ictx);
        return Error::ok();
    }
    if (rt->rpi_v3d && rt->rpi_v3d->is_initialized()) {
        if (rt->v3d_ctx && rt->v3d_ctx->gles_is_initialized()) return Error::ok();
        auto v3ctx = make_unique<V3dGlEs3Context>();
        if (!v3ctx) return Error{ErrorCode::OutOfRange, 0};
        const Error e = v3ctx->init(*rt->dm->pages(), *rt->rpi_v3d, rt->rpi_hvs.get());
        if (e.is_err()) return e;
        rt->dm->register_gles3_driver(v3ctx.get(), v3ctx->backend_name());
        rt->v3d_ctx = keel::move(v3ctx);
        return Error::ok();
    }
    if (rt->mali_gpu && rt->mali_gpu->is_initialized() && rt->mali_gpu->has_3d_ready()) {
        if (rt->mali_ctx && rt->mali_ctx->gles_is_initialized()) return Error::ok();
        auto mctx = make_unique<MaliGlEs3Context>();
        if (!mctx) return Error{ErrorCode::OutOfRange, 0};
        const Error e = mctx->init(*rt->dm->pages(), *rt->mali_gpu, rt->rk_vop2.get());
        if (e.is_err()) return e;
        rt->dm->register_gles3_driver(mctx.get(), mctx->backend_name());
        rt->mali_ctx = keel::move(mctx);
        return Error::ok();
    }
    return Error{ErrorCode::NotSupported, 0};
}

void native_gles3_release_trampoline(void* ctx) noexcept {
    auto* rt = static_cast<BootDriverRuntime*>(ctx);
    if (!rt) return;
    if (rt->virgl_ctx) {
        rt->virgl_ctx->shutdown();
        rt->virgl_ctx.reset();
    }
    if (rt->intel_ctx) {
        rt->intel_ctx->shutdown();
        rt->intel_ctx.reset();
    }
    if (rt->v3d_ctx) {
        rt->v3d_ctx->shutdown();
        rt->v3d_ctx.reset();
    }
    if (rt->mali_ctx) {
        rt->mali_ctx->shutdown();
        rt->mali_ctx.reset();
    }
}

CMDECK_ABI i32 probe_ps2(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->config().init_input) return -1;
    auto& rt = runtime();
    rt.dm = dm;
    keel::discard(rt.ps2_kbd.init());
    keel::discard(rt.ps2_mouse.init());
    dm->register_keyboard_source(&rt);
    dm->register_pointer_source(&rt);
    return 0;
}

CMDECK_ABI i32 probe_i2c_hid(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->config().init_input) return -1;
    auto& rt = runtime();
    rt.dm = dm;

    usize bus_idx = 0u;
    if (dm->is_pcie_ready()) {
        const auto devs = dm->pcie_bus().devices();
        for (usize i = 0u; i < devs.size() && bus_idx < rt.i2c_buses.size(); ++i) {
            const PcieDeviceInfo& pd = devs[i];
            if (pd.class_code != 0x0Cu || pd.subclass != 0x80u || pd.vendor_id != 0x8086u) continue;
            if (pd.bdf.device == 0x1Eu || pd.bdf.device == 0x1Fu) continue;
            auto ctrl = make_unique<DwI2cController>();
            if (ctrl && ctrl->init_pci(dm->pcie_bus(), pd).is_ok()) {
                rt.i2c_buses[bus_idx++] = keel::move(ctrl);
            }
        }
    }

#if defined(__x86_64__)
    // Probe AMD FCH DesignWare I2C MMIO controllers ONLY on AuthenticAMD CPUs.
    // On Intel CPUs 0xFEDC0000 is MCHBAR (memory controller registers) and must never be touched!
    if (bus_idx == 0u && is_authentic_amd_x86()) {
        static constexpr u64 kAmdFchI2cBases[4] = {
            0xFEDC2000ULL, 0xFEDC3000ULL, 0xFEDC4000ULL, 0xFEDC5000ULL,
        };
        for (u64 base : kAmdFchI2cBases) {
            if (bus_idx >= rt.i2c_buses.size()) break;
            auto ctrl = make_unique<DwI2cController>();
            if (ctrl && ctrl->init_phys(base, 0x1000u).is_ok()) {
                rt.i2c_buses[bus_idx++] = keel::move(ctrl);
            }
        }
    }
    StaticArray<u16, AcpiInfo::kMaxI2cHid> hint_addrs{};
    StaticArray<u16, AcpiInfo::kMaxI2cHid> hint_regs{};
    usize hint_cnt = 0u;
    if (const AcpiInfo* acpi = dm->acpi_info()) {
        hint_cnt = (acpi->i2c_hid_count <= AcpiInfo::kMaxI2cHid)
                       ? as<usize>(acpi->i2c_hid_count)
                       : AcpiInfo::kMaxI2cHid;
        for (usize h = 0u; h < hint_cnt; ++h) {
            hint_addrs[h] = acpi->i2c_hid_entries[h].slave_addr;
            hint_regs[h] = acpi->i2c_hid_entries[h].hid_desc_reg;
        }
    }
    const ArrayRef<u16> addrs_ref(hint_addrs.data(), hint_cnt);
    const ArrayRef<u16> regs_ref(hint_regs.data(), hint_cnt);
#else
    const ArrayRef<u16> addrs_ref{};
    const ArrayRef<u16> regs_ref{};
#endif

    for (usize b = 0u; b < bus_idx && rt.touchpad_count < rt.touchpads.size(); ++b) {
        auto tp = make_unique<I2cHidTouchpad>();
        if (tp && tp->init_auto_probe(*rt.i2c_buses[b], addrs_ref, regs_ref).is_ok()) {
            keel::println("[CMDECK] I2C-HID Touchpad: bus={} addr=0x{:x} ptp={}",
                          b, tp->slave_addr(), tp->is_ptp_mode() ? "yes" : "no");
            rt.touchpads[rt.touchpad_count++] = keel::move(tp);
        }
    }
    dm->set_touchpad_count_provider(&rt, &touchpad_count_trampoline);
    if (rt.touchpad_count > 0u) {
        dm->register_pointer_source(&rt);
        return 0;
    }
    return -1;
}

CMDECK_ABI i32 probe_xhci(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->is_pcie_ready() || !dm->pages()) return -1;
    auto& rt = runtime();
    rt.dm = dm;

    const u32 rt_cpu = (online_cpu_count() > 1u) ? (online_cpu_count() - 1u) : 0u;
    usize found = 0u;
    for (usize idx = 0u; idx < kMaxXhciSlots; ++idx) {
        const PcieDeviceInfo* dev = dm->pcie_bus().find_by_class(0x0Cu, 0x03u, 0x30u, idx);
        if (!dev) break;
        XhciSlotState& slot = rt.xhci_slots[idx];
        slot.bus.set_bus_id(as<u8>(idx));
        keel::discard(slot.xhci.enable_irq(dm->pcie_bus(), *dev, rt_cpu));
        if (slot.xhci.init_pci(*dm->pages(), dm->pcie_bus(), *dev).is_err()) {
            slot.xhci.shutdown();
            continue;
        }
        slot.active = true;
        keel::discard(slot.bus.enumerate(*dm->pages(), slot.xhci));
        if (dm->config().init_input) {
            rt.attach_hid_for_slot(*dm->pages(), slot);
        }

        // Probe USB Mass Storage BOT drives (class 0x08, protocol 0x50 — skip UASP 0x62).
        usize slot_msc = rt.attach_msc_for_slot(slot);
        // Real SuperSpeed USB 3.0 flash drives often complete link training 200-800 ms after HCRST.
        if (slot_msc == 0u && dm->config().mount_data_vfs && !slot.xhci.is_virtualized()) {
            for (u32 wait_step = 0u; wait_step < 32u && slot_msc == 0u; ++wait_step) {
                sleep_us(25000u);
                const auto hp = slot.bus.poll_hotplug(*dm->pages());
                if (hp.added > 0u) {
                    if (dm->config().init_input) {
                        rt.attach_hid_for_slot(*dm->pages(), slot);
                    }
                    slot_msc += rt.attach_msc_for_slot(slot);
                }
            }
        }
        ++found;
    }
    if (found > 0u) {
        dm->set_hotplug_poller(&rt, &hotplug_poll_trampoline);
        dm->set_usb_telemetry_provider(&rt, &usb_telemetry_trampoline);
    }
    return (found > 0u) ? 0 : -1;
}

CMDECK_ABI i32 probe_storage_pci_fdt(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->pages()) return -1;
    auto& rt = runtime();
    rt.dm = dm;
    usize found = 0u;

    // 1. FDT MMIO VirtIO-Blk devices (aarch64, riscv64, loongarch64).
    if (const FdtSummary* fdt = dm->fdt_summary()) {
        for (usize i = 0u; i < fdt->virtio_mmio_count; ++i) {
            auto vb = make_unique<VirtioBlkDevice>();
            if (vb && vb->init_mmio(*dm->pages(), fdt->virtio_mmio_bases[i]).is_ok()) {
                dm->register_block_device(keel::move(vb), "VirtIO-Blk");
                ++found;
            }
        }
    }

    if (!dm->is_pcie_ready()) {
        return (found > 0u) ? 0 : -1;
    }

    const auto devs = dm->pcie_bus().devices();
    for (usize i = 0u; i < devs.size(); ++i) {
        const PcieDeviceInfo& pd = devs[i];
        if (pd.vendor_id == 0x1AF4u && (pd.device_id == 0x1042u || pd.device_id == 0x1001u)) {
            auto vb = make_unique<VirtioBlkDevice>();
            if (vb && vb->init_pci(*dm->pages(), dm->pcie_bus(), pd).is_ok()) {
                dm->register_block_device(keel::move(vb), "VirtIO-Blk");
                ++found;
            }
        } else if (pd.class_code == 0x01u && pd.subclass == 0x08u && pd.prog_if == 0x02u) {
            auto nv = make_unique<NvmeDevice>();
            if (nv && nv->init_pci(*dm->pages(), dm->pcie_bus(), pd).is_ok()) {
                dm->register_block_device(keel::move(nv), "NVMe");
                ++found;
            }
        } else if (is_intel_vmd_pci_id(pd.vendor_id, pd.device_id) ||
                   (pd.class_code == 0x01u && pd.subclass == 0x04u)) {
            if (rt.vmd_count < rt.vmd_domains.size()) {
                auto vmd = make_unique<VmdPciDomain>();
                if (vmd && vmd->init_pci(dm->pcie_bus(), pd).is_ok()) {
                    bool any_vmd_nvme = false;
                    const auto vdevs = vmd->bus().devices();
                    for (usize j = 0u; j < vdevs.size(); ++j) {
                        const PcieDeviceInfo& nv_pci = vdevs[j];
                        if (nv_pci.class_code != 0x01u || nv_pci.subclass != 0x08u || nv_pci.prog_if != 0x02u) continue;
                        auto nv = make_unique<NvmeDevice>();
                        if (nv && nv->init_pci(*dm->pages(), vmd->bus(), nv_pci).is_ok()) {
                            dm->register_block_device(keel::move(nv), "VMD-NVMe");
                            any_vmd_nvme = true;
                            ++found;
                        }
                    }
                    if (any_vmd_nvme) {
                        rt.vmd_domains[rt.vmd_count++] = keel::move(vmd);
                    }
                }
            }
        } else if (pd.class_code == 0x01u && pd.subclass == 0x06u && pd.prog_if == 0x01u) {
            // Enumerate all active SATA AHCI ports on this controller.
            for (u32 min_p = 0u; min_p < 32u;) {
                auto ah = make_unique<AhciDevice>();
                if (!ah || ah->init_pci(*dm->pages(), dm->pcie_bus(), pd, min_p).is_err()) {
                    break;
                }
                min_p = ah->active_port() + 1u;
                dm->register_block_device(keel::move(ah), "AHCI");
                ++found;
            }
        } else if (pd.class_code == 0x08u && pd.subclass == 0x05u) {
            auto sd = make_unique<SdhciBlockDevice>();
            if (sd && sd->init_pci(dm->pcie_bus(), pd).is_ok()) {
                dm->register_block_device(keel::move(sd), "SDHCI");
                ++found;
            }
        }
    }
    return (found > 0u) ? 0 : -1;
}

CMDECK_ABI i32 probe_nics(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->pages()) return -1;

    auto& rt = runtime();
    rt.dm = dm;
    dm->set_network_hotplug_fn(&rt, &net_hotplug_trampoline);

    StaticArray<UsbBus*, kMaxXhciSlots> usb_buses{};
    const usize usb_bus_count = rt.collect_active_usb_buses(usb_buses.as_mut_ref());
    auto nic = probe_best_nic(
        *dm->pages(),
        dm->is_pcie_ready() ? &dm->pcie_bus() : nullptr,
        ArrayRef<UsbBus*>(usb_buses.data(), usb_bus_count),
        dm->fdt_summary()
    );
    if (nic) {
        const StringRef dname = nic->driver_name();
        keel::println("[CMDECK] NIC bound: {}", dname);
        dm->register_nic(keel::move(nic), dname);
        return 0;
    }
    return -1;
}

CMDECK_ABI i32 probe_virtio_gpu(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->config().map_framebuffer || !dm->pages()) return -1;
    auto& rt = runtime();
    rt.dm = dm;
    const BootVideoOverride ov = parse_boot_video_cmdline(boot_cmdline());
    const u32 pref_w = ov.has_resolution ? ov.width : (dm->has_framebuffer() ? dm->framebuffer_info().width : 1280u);
    const u32 pref_h = ov.has_resolution ? ov.height : (dm->has_framebuffer() ? dm->framebuffer_info().height : 800u);
    bool vgpu_ok = false;
    if (dm->is_pcie_ready()) {
        if (const PcieDeviceInfo* pd = dm->pcie_bus().find_by_vendor(kVirtioGpuPciVendorId, kVirtioGpuPciDeviceId)) {
            vgpu_ok = rt.vgpu.init_pci(*dm->pages(), dm->pcie_bus(), *pd, pref_w, pref_h, ov.has_resolution, ov.dpi).is_ok();
        }
    }
    if (!vgpu_ok) {
        if (const FdtSummary* fdt = dm->fdt_summary()) {
            for (usize i = 0u; i < fdt->virtio_mmio_count; ++i) {
                if (rt.vgpu.init_mmio(*dm->pages(), fdt->virtio_mmio_bases[i], pref_w, pref_h, ov.has_resolution, ov.dpi).is_ok()) {
                    vgpu_ok = true;
                    break;
                }
            }
        }
    }
    if (vgpu_ok && rt.vgpu.is_initialized()) {
        dm->register_display_driver(&rt.vgpu, rt.vgpu.backend_name());
        dm->register_gles3_hooks(&rt, &native_gles3_ensure_trampoline, &native_gles3_release_trampoline);
        keel::println("[CMDECK] VirtIO-GPU: {}x{} virgl={}",
                      rt.vgpu.width(), rt.vgpu.height(), rt.vgpu.has_virgl() ? "yes" : "no");
        return 0;
    }
    return -1;
}

CMDECK_ABI i32 probe_native_gpu(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->config().map_framebuffer || !dm->pages()) return -1;
    auto& rt = runtime();
    if (rt.vgpu.is_initialized()) return -1;
    rt.dm = dm;
    const BootVideoOverride ov = parse_boot_video_cmdline(boot_cmdline());
    const StringRef cmd = boot_cmdline();

#if defined(__x86_64__)
    // Register GpuPciCore descriptors for all PCI class 0x03 GPUs (active display AND headless secondary dGPUs).
    if (dm->is_pcie_ready()) {
        const auto all_devs = dm->pcie_bus().devices();
        for (usize i = 0u; i < all_devs.size(); ++i) {
            const PcieDeviceInfo& pd = all_devs[i];
            if (pd.class_code != 0x03u) continue;
            GpuPciCore core{};
            core.pci_bdf = pd.bdf;
            core.vendor_id = pd.vendor_id;
            core.device_id = pd.device_id;
            core.class_code = pd.class_code;
            core.subclass = pd.subclass;
            core.prog_if = pd.prog_if;
            core.revision_id = pd.revision;
            if (pd.bars[0].is_mmio) {
                core.bar0_phys = pd.bars[0].phys_addr;
                core.bar0_size = pd.bars[0].size;
            }
            if (pd.bars[1].is_mmio) {
                core.bar1_phys = pd.bars[1].phys_addr;
                core.bar1_size = pd.bars[1].size;
            }
            if (pd.bars[2].is_mmio) {
                core.bar2_phys = pd.bars[2].phys_addr;
                core.bar2_size = pd.bars[2].size;
            }
            keel::discard(global_gpu_compute_registry().register_pci_core(core));
        }
    }

    const bool want_intel = (cmd.find("display=native") != kInvalidIndex) ||
                            (cmd.find("display=intel") != kInvalidIndex);
    const bool want_amd = (cmd.find("display=native") != kInvalidIndex) ||
                          (cmd.find("display=amd") != kInvalidIndex);
    const bool want_nvidia = (cmd.find("display=native") != kInvalidIndex) ||
                             (cmd.find("display=nvidia") != kInvalidIndex);
    if (want_intel && dm->is_pcie_ready()) {
        const auto devs = dm->pcie_bus().devices();
        for (usize i = 0u; i < devs.size(); ++i) {
            const PcieDeviceInfo& pd = devs[i];
            if (pd.class_code != 0x03u) continue;
            if (!classify_intel_gpu_pci_id(pd.vendor_id, pd.device_id).has_value()) continue;
            auto ig = make_unique<IntelGpuDevice>();
            if (!ig) break;
            IntelGpuInitOptions opts{};
            opts.pref_width = dm->has_framebuffer() ? dm->framebuffer_info().width : 1280u;
            opts.pref_height = dm->has_framebuffer() ? dm->framebuffer_info().height : 800u;
            opts.pref_dpi = ov.dpi;
            opts.enable_3d = dm->config().init_3d_gles3;
            Array<u8> guc_fw{};
            if (dm->is_data_mounted() && dm->config().init_3d_gles3) {
                static constexpr StringRef kGucPaths[3] = {
                    "/data/firmware/i915/adlp_guc_70.bin",
                    "/data/firmware/i915/tgl_guc_70.bin",
                    "/data/firmware/i915/guc.bin",
                };
                for (StringRef gp : kGucPaths) {
                    auto fr = keel::fs_read_file(gp);
                    if (fr.is_ok() && !fr.value().empty()) {
                        guc_fw = keel::move(fr.value());
                        opts.guc_firmware_blob = ByteRef(guc_fw.data(), guc_fw.size());
                        break;
                    }
                }
            }
            if (ig->init_pci(*dm->pages(), dm->pcie_bus(), pd, opts).is_ok()) {
                dm->register_display_driver(ig.get(), ig->backend_name());
                dm->register_gles3_hooks(&rt, &native_gles3_ensure_trampoline, &native_gles3_release_trampoline);
                keel::discard(global_gpu_compute_registry().update_pci_core_display(
                    pd.bdf, ig.get(), 0u, 256ULL << 20));
                keel::println("[CMDECK] Intel GPU: {} (3d={})", ig->backend_name(), ig->has_3d_engine() ? "yes" : "no");
                rt.intel_gpu = keel::move(ig);
                return 0;
            }
        }
    }
    if (want_amd && dm->is_pcie_ready()) {
        const auto devs = dm->pcie_bus().devices();
        for (usize i = 0u; i < devs.size(); ++i) {
            const PcieDeviceInfo& pd = devs[i];
            if (pd.class_code != 0x03u) continue;
            if (!classify_amd_gpu_pci_id(pd.vendor_id, pd.device_id).has_value()) continue;
            auto ag = make_unique<AmdDisplayDevice>();
            if (!ag) break;
            if (ag->init_pci(*dm->pages(), dm->pcie_bus(), pd, 2u).is_ok()) {
                dm->register_display_driver(ag.get(), ag->backend_name());
                keel::discard(global_gpu_compute_registry().update_pci_core_display(
                    pd.bdf, ag.get(), 0u, 256ULL << 20));
                keel::println("[CMDECK] AMD Display: {}", ag->backend_name());
                rt.amd_gpu = keel::move(ag);
                return 0;
            }
        }
    }
    if (want_nvidia && dm->is_pcie_ready()) {
        const auto devs = dm->pcie_bus().devices();
        for (usize i = 0u; i < devs.size(); ++i) {
            const PcieDeviceInfo& pd = devs[i];
            if (pd.class_code != 0x03u || pd.vendor_id != kNvidiaPciVendorId) continue;
            auto ng = make_unique<NvidiaDisplayDevice>();
            if (!ng) break;
            NvidiaDisplayInitOptions nopts{};
            if (dm->has_framebuffer()) {
                const auto& bfb = dm->framebuffer_info();
                nopts.pref_width = bfb.width;
                nopts.pref_height = bfb.height;
                nopts.pref_pitch_bytes = bfb.pitch_bytes;
                nopts.boot_fb_phys = bfb.phys_base;
                nopts.pref_dpi = bfb.dpi_hint;
            }
            if (ov.dpi != 0u) {
                nopts.pref_dpi = ov.dpi;
            }
            nopts.scanout_buffers = 2u;
            if (ng->init_pci(*dm->pages(), dm->pcie_bus(), pd, nopts).is_ok()) {
                dm->register_display_driver(ng.get(), ng->backend_name());
                keel::discard(global_gpu_compute_registry().update_pci_core_display(
                    pd.bdf, ng.get(), 0u, 256ULL << 20));
                keel::println("[CMDECK] NVIDIA Display: {} (head={} wndw={} iso={})",
                              ng->backend_name(),
                              ng->active_head(),
                              ng->active_window(),
                              ng->using_vram_iso() ? "vram-bar1" : "host-dma");
                rt.nvidia_gpu = keel::move(ng);
                return 0;
            }
        }
    }
#elif defined(__aarch64__)
    keel::discard(ov);
    keel::discard(cmd);
    if (const FdtSummary* fdt = dm->fdt_summary()) {
        const u32 pref_w = dm->has_framebuffer() ? dm->framebuffer_info().width : 1280u;
        const u32 pref_h = dm->has_framebuffer() ? dm->framebuffer_info().height : 800u;
        if (fdt->bcm_hvs_base != 0u) {
            if (fdt->bcm_mbox_base != 0u) {
                auto mb = make_unique<VcMailbox>();
                if (mb && mb->init_fdt(*dm->pages(), *fdt).is_ok()) {
                    keel::discard(mb->set_power_state(VcMailbox::kPowerDeviceV3d, true));
                    keel::discard(mb->set_clock_rate(VcMailbox::kClockV3d,
                                                     fdt->bcm_is_2712 ? 800000000u : 500000000u));
                    rt.rpi_mbox = keel::move(mb);
                }
            }
            auto rpi = make_unique<RpiHvsDisplayDevice>();
            if (rpi && rpi->init_fdt(*dm->pages(), *fdt, pref_w, pref_h).is_ok()) {
                dm->register_display_driver(rpi.get(), rpi->backend_name());
                if (dm->config().init_3d_gles3 && fdt->bcm_v3d_hub_base != 0u) {
                    auto vd = make_unique<V3dDevice>();
                    if (vd && vd->init_fdt(*dm->pages(), *fdt).is_ok()) {
                        rt.rpi_v3d = keel::move(vd);
                        dm->register_gles3_hooks(&rt, &native_gles3_ensure_trampoline, &native_gles3_release_trampoline);
                    }
                }
                keel::println("[CMDECK] RPi Display: {}", rpi->backend_name());
                rt.rpi_hvs = keel::move(rpi);
                return 0;
            }
        }
        if (fdt->rk_vop2_base != 0u) {
            auto rk = make_unique<RkVop2DisplayDevice>();
            if (rk && rk->init_fdt(*dm->pages(), *fdt, pref_w, pref_h).is_ok()) {
                dm->register_display_driver(rk.get(), rk->backend_name());
                if (dm->config().init_3d_gles3 && fdt->mali_gpu_base != 0u) {
                    Array<u8> csf_fw{};
                    ByteRef csf_ref{};
                    if (dm->is_data_mounted() && fdt->mali_is_valhall_csf) {
                        auto fr = keel::fs_read_file("/data/firmware/arm/mali/arch10.8/mali_csffw.bin");
                        if (fr.is_ok() && !fr.value().empty()) {
                            csf_fw = keel::move(fr.value());
                            csf_ref = ByteRef(csf_fw.data(), csf_fw.size());
                        }
                    }
                    auto md = make_unique<MaliDevice>();
                    if (md && md->init_fdt(*dm->pages(), *fdt, csf_ref).is_ok()) {
                        rt.mali_gpu = keel::move(md);
                        dm->register_gles3_hooks(&rt, &native_gles3_ensure_trampoline, &native_gles3_release_trampoline);
                    }
                }
                keel::println("[CMDECK] Rockchip Display: {}", rk->backend_name());
                rt.rk_vop2 = keel::move(rk);
                return 0;
            }
        }
    }
#else
    keel::discard(ov);
    keel::discard(cmd);
#endif
    return -1;
}

CMDECK_ABI i32 probe_audio(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->pages()) return -1;
    auto& rt = runtime();

    // 1. Prefer attached USB Audio interfaces (UAC 1.0 / 2.0).
    StaticArray<UsbBus*, kMaxXhciSlots> usb_buses{};
    const usize usb_bus_count = rt.collect_active_usb_buses(usb_buses.as_mut_ref());
    if (usb_bus_count > 0u) {
        const ArrayRef<UsbBus*> buses_ref(usb_buses.data(), usb_bus_count);
        if (!usb_audio_is_bus_attached()) {
            keel::discard(usb_audio_attach_buses(*dm->pages(), buses_ref));
        } else {
            keel::discard(usb_audio_sync_buses(*dm->pages(), buses_ref));
        }
        const usize ucount = usb_audio_device_count();
        for (usize i = 0u; i < ucount; ++i) {
            keel::Arc<UsbAudioDevice> udev = usb_audio_device_at(i);
            if (!udev || udev->max_output_channels() == 0u) continue;
            auto adapter = make_unique<UsbAudioDriverAdapter>();
            if (adapter && adapter->init(keel::move(udev)).is_ok()) {
                const StringRef cname = adapter->codec_name();
                keel::println("[CMDECK] Audio: usb-audio device={}", cname);
                dm->register_audio_driver(keel::move(adapter), cname);
                return 0;
            }
        }
    }

    // 2. Scan PCI Intel HDA / AMD Azalia / Smart Sound DSP controllers, preferring analog over HDMI.
    if (!dm->is_pcie_ready()) return -1;
    UniquePtr<HdaAudioDevice> hdmi_fallback{};
    const auto devs = dm->pcie_bus().devices();
    for (usize i = 0u; i < devs.size(); ++i) {
        const PcieDeviceInfo& pd = devs[i];
        const bool is_hda = (pd.class_code == 0x04u && pd.subclass == 0x03u);
        const bool is_dsp = (pd.class_code == 0x04u && pd.subclass == 0x01u &&
                             (pd.vendor_id == 0x8086u || pd.vendor_id == 0x1022u));
        if (!is_hda && !is_dsp) continue;
        auto hda = make_unique<HdaAudioDevice>();
        if (hda && hda->init_pci(*dm->pages(), dm->pcie_bus(), pd).is_ok()) {
            if (!hda->route_info().is_hdmi) {
                const StringRef cname = hda->codec_name().empty() ? hda->backend_name() : hda->codec_name();
                keel::println("[CMDECK] Audio: {} codec={}", hda->backend_name(), cname);
                dm->register_audio_driver(keel::move(hda), cname);
                return 0;
            }
            if (!hdmi_fallback) {
                hdmi_fallback = keel::move(hda);
            }
        }
    }
    if (hdmi_fallback) {
        const StringRef cname = hdmi_fallback->codec_name().empty() ? hdmi_fallback->backend_name() : hdmi_fallback->codec_name();
        keel::println("[CMDECK] Audio: {} codec={}", hdmi_fallback->backend_name(), cname);
        dm->register_audio_driver(keel::move(hdmi_fallback), cname);
        return 0;
    }
    return -1;
}

CMDECK_ABI i32 probe_nvidia_compute(const CmdeckKernelApi* api) noexcept;

CMDECK_ABI u32 active_nvidia_compute_count() noexcept {
    return as<u32>(runtime().nvidia_compute_count);
}

const CmdeckNvidiaComputeCtlService g_nvidia_compute_ctl_svc{
    1u,
    as<u32>(sizeof(CmdeckNvidiaComputeCtlService)),
    &probe_nvidia_compute,
    &active_nvidia_compute_count,
};

CMDECK_ABI i32 probe_nvidia_compute(const CmdeckKernelApi* api) noexcept {
    if (!api || !api->device_manager) return -1;
    auto* dm = static_cast<DeviceManager*>(api->device_manager);
    if (!dm->pages() || !dm->is_pcie_ready()) return -1;

    keel::discard(dm->register_service("gpu.compute.nvidia.ctl",
                                       const_cast<CmdeckNvidiaComputeCtlService*>(&g_nvidia_compute_ctl_svc)));

    const StringRef cmd = boot_cmdline();
    if (cmd.find("compute=off") != kInvalidIndex || cmd.find("nvidia_compute=0") != kInvalidIndex) {
        return -1;
    }

    auto& rt = runtime();
    rt.dm = dm;
    const auto devs = dm->pcie_bus().devices();
    usize bound = 0u;
    for (usize i = 0u; i < devs.size() && rt.nvidia_compute_count < rt.nvidia_compute_gpus.size(); ++i) {
        const PcieDeviceInfo& pd = devs[i];
        if (pd.class_code != 0x03u || pd.vendor_id != kNvidiaPciVendorId) continue;
        bool already_bound = false;
        for (usize k = 0u; k < rt.nvidia_compute_count; ++k) {
            if (rt.nvidia_compute_bdfs[k] == pd.bdf) {
                already_bound = true;
                break;
            }
        }
        if (already_bound) continue;

        const auto cls = classify_nvidia_gpu_pci_id(pd.vendor_id, pd.device_id);
        if (!cls.has_value()) continue;

        NvidiaComputeInitOptions copts{};
        if (const auto core = global_gpu_compute_registry().find_pci_core(pd.bdf); core.has_value()) {
            copts.shares_engine_with_ui = core.value().shares_engine_with_ui;
            copts.reserved_display_bytes = core.value().reserved_display_bytes;
        }

        Array<u8> gsp_fw{};
        Array<u8> booter_fw{};
        if (dm->is_data_mounted() && !cls.value().firmware_dir.empty()) {
            String p1 = String::from("/data/firmware/nvidia/");
            p1.append(cls.value().firmware_dir);
            p1.append("/gsp.bin");
            auto fr1 = keel::fs_read_file(p1.as_ref());
            if (fr1.is_ok() && !fr1.value().empty()) {
                gsp_fw = keel::move(fr1.value());
            } else {
                String p2 = String::from("/data/firmware/nvidia/");
                p2.append(cls.value().firmware_dir);
                p2.append("/gsp/gsp-570.bin");
                auto fr2 = keel::fs_read_file(p2.as_ref());
                if (fr2.is_ok() && !fr2.value().empty()) {
                    gsp_fw = keel::move(fr2.value());
                }
            }
            if (!gsp_fw.empty()) {
                copts.gsp_firmware_blob = ByteRef(gsp_fw.data(), gsp_fw.size());
            }

            // Load Heavy-Secure SEC2 `booter_load.bin` (`booter_load-570.bin`) for PLM WPR2 setup
            String b1 = String::from("/data/firmware/nvidia/");
            b1.append(cls.value().firmware_dir);
            b1.append("/booter_load.bin");
            auto br1 = keel::fs_read_file(b1.as_ref());
            if (br1.is_ok() && !br1.value().empty()) {
                booter_fw = keel::move(br1.value());
            } else {
                String b2 = String::from("/data/firmware/nvidia/");
                b2.append(cls.value().firmware_dir);
                b2.append("/gsp/booter_load-570.bin");
                auto br2 = keel::fs_read_file(b2.as_ref());
                if (br2.is_ok() && !br2.value().empty()) {
                    booter_fw = keel::move(br2.value());
                }
            }
            if (!booter_fw.empty()) {
                copts.booter_load_blob = ByteRef(booter_fw.data(), booter_fw.size());
            }
        }
        if (copts.gsp_firmware_blob.empty()) {
            copts.allow_simulated_gsp = (cmd.find("nvidia_gsp=sim") != kInvalidIndex);
            copts.enable_host_execution_mirror = copts.allow_simulated_gsp;
        }

        auto nvc = make_unique<NvidiaComputeDevice>();
        if (!nvc) break;
        if (nvc->init_pci(*dm->pages(), dm->pcie_bus(), pd, copts).is_ok()) {
            const CmdeckGpuComputeOps ops = nvc->make_abi_ops();
            if (const auto ar = global_gpu_compute_registry().register_adapter(ops); ar.is_ok()) {
                if (rt.nvidia_compute_count == 0u) {
                    keel::discard(dm->register_service("gpu.compute.nvidia", nvc.get()));
                }
                GpuComputeCaps caps{};
                keel::discard(nvc->query_caps(caps));
                keel::println("[CMDECK] NVIDIA Compute #{}: {} sm={} usable_vram={} MiB mode={}",
                              ar.value(),
                              nvc->chip_info().name,
                              nvc->chip_info().sm_version,
                              caps.usable_vram_bytes >> 20,
                              caps.shares_engine_with_ui ? "shared-display+compute" : "dedicated-headless-dgpu");
                rt.nvidia_compute_bdfs[rt.nvidia_compute_count] = pd.bdf;
                rt.nvidia_compute_gpus[rt.nvidia_compute_count++] = keel::move(nvc);
                ++bound;
            }
        }
    }
    return (rt.nvidia_compute_count > 0u || bound > 0u) ? 0 : -1;
}

CMDECK_ABI void remove_boot_rt(const CmdeckKernelApi*) noexcept {
    auto& rt = runtime();
    if (usb_audio_is_bus_attached()) {
        usb_audio_detach_bus();
    }
    native_gles3_release_trampoline(&rt);
    for (usize i = 0u; i < rt.nvidia_compute_count; ++i) {
        if (rt.nvidia_compute_gpus[i]) {
            global_gpu_compute_registry().unregister_adapter(rt.nvidia_compute_gpus[i].get());
            rt.nvidia_compute_gpus[i]->shutdown();
            rt.nvidia_compute_gpus[i].reset();
        }
    }
    rt.nvidia_compute_count = 0u;
    global_gpu_compute_registry().clear();
    if (rt.mali_gpu) { rt.mali_gpu->shutdown(); rt.mali_gpu.reset(); }
    if (rt.rk_vop2) { rt.rk_vop2->shutdown(); rt.rk_vop2.reset(); }
    if (rt.rpi_v3d) { rt.rpi_v3d->shutdown(); rt.rpi_v3d.reset(); }
    if (rt.rpi_hvs) { rt.rpi_hvs->shutdown(); rt.rpi_hvs.reset(); }
    if (rt.rpi_mbox) { rt.rpi_mbox->shutdown(); rt.rpi_mbox.reset(); }
    if (rt.nvidia_gpu) { rt.nvidia_gpu->shutdown(); rt.nvidia_gpu.reset(); }
    if (rt.amd_gpu) { rt.amd_gpu->shutdown(); rt.amd_gpu.reset(); }
    if (rt.intel_gpu) { rt.intel_gpu->shutdown(); rt.intel_gpu.reset(); }
    rt.vgpu.shutdown();
    for (usize i = 0u; i < rt.touchpads.size(); ++i) rt.touchpads[i].reset();
    rt.touchpad_count = 0u;
    for (usize i = 0u; i < rt.i2c_buses.size(); ++i) rt.i2c_buses[i].reset();
    for (usize i = 0u; i < kMaxXhciSlots; ++i) {
        for (usize k = 0u; k < kMaxKbdPerBus; ++k) rt.xhci_slots[i].keyboards[k].shutdown();
        for (usize p = 0u; p < kMaxPtrPerBus; ++p) rt.xhci_slots[i].pointers[p].shutdown();
        rt.xhci_slots[i].bus.shutdown();
        rt.xhci_slots[i].xhci.shutdown();
        rt.xhci_slots[i].msc_bound_count = 0u;
        rt.xhci_slots[i].active = false;
    }
    for (usize i = 0u; i < rt.vmd_count; ++i) {
        rt.vmd_domains[i].reset();
    }
    rt.vmd_count = 0u;
    rt.dm = nullptr;
}

} // namespace

CMDECK_DRIVER(ps2, DriverClass::Input, 10u, "ps2_kbd_mouse", &probe_ps2, nullptr)
CMDECK_DRIVER(i2c_hid, DriverClass::Input, 15u, "i2c_hid_touchpad", &probe_i2c_hid, nullptr)
CMDECK_DRIVER(xhci_usb, DriverClass::Bus, 20u, "xhci_usb_msc_hid", &probe_xhci, &remove_boot_rt)
CMDECK_DRIVER(storage_pci_fdt, DriverClass::Storage, 30u, "storage_pci_fdt", &probe_storage_pci_fdt, nullptr)
CMDECK_DRIVER(wired_nic, DriverClass::Net, 40u, "wired_nic", &probe_nics, nullptr)
CMDECK_DRIVER(virtio_gpu, DriverClass::Display, 50u, "virtio_gpu", &probe_virtio_gpu, nullptr)
CMDECK_DRIVER(native_gpu, DriverClass::Display, 55u, "native_gpu", &probe_native_gpu, nullptr)
CMDECK_DRIVER(audio_hda_usb, DriverClass::Audio, 60u, "audio_hda_usb", &probe_audio, nullptr)
CMDECK_DRIVER(nvidia_compute, DriverClass::Gpu3d, 70u, "nvidia_compute", &probe_nvidia_compute, nullptr)

void register_boot_drivers() noexcept {
    auto& reg = global_driver_registry();
    keel::discard(reg.register_driver(cmdeck_builtin_driver_ps2()));
    keel::discard(reg.register_driver(cmdeck_builtin_driver_i2c_hid()));
    keel::discard(reg.register_driver(cmdeck_builtin_driver_xhci_usb()));
    keel::discard(reg.register_driver(cmdeck_builtin_driver_storage_pci_fdt()));
    keel::discard(reg.register_driver(cmdeck_builtin_driver_wired_nic()));
    keel::discard(reg.register_driver(cmdeck_builtin_driver_virtio_gpu()));
    keel::discard(reg.register_driver(cmdeck_builtin_driver_native_gpu()));
    keel::discard(reg.register_driver(cmdeck_builtin_driver_audio_hda_usb()));
    keel::discard(reg.register_driver(cmdeck_builtin_driver_nvidia_compute()));
}

} // namespace cmdeck::drivers

#else

namespace cmdeck::drivers {
void register_boot_drivers() noexcept {}
} // namespace cmdeck::drivers

#endif // KEEL_FREESTANDING
