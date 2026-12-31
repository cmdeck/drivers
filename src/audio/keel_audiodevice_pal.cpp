#include "cmdeck/drivers/usb_audio.h"

#if defined(KEEL_FREESTANDING) && defined(CMDECK_DRIVERS_HAS_KEEL_AUDIODEVICE)

#include "audiodevice_internal.h"
#include "cmdeck/drivers/xhci.h"
#include "cmdeck/kernel/sched.h"
#include "keel/algo.h"
#include "keel/format.h"
#include "keel/smart_ptr.h"
#include "keel/thread.h"

namespace keel::audiodevice::detail {

namespace {

struct UsbAudioBackendContext {
    Allocator* alloc = nullptr;
    Mutex cb_mutex{};
    DeviceChangeCallback change_cb{};
};

struct HotplugRegistry {
    Mutex mu{};
    StaticArray<UsbAudioBackendContext*, 16> contexts{};
    usize count = 0u;
    bool listener_installed = false;
};

HotplugRegistry& hotplug_registry() noexcept {
    static HotplugRegistry g_reg{};
    return g_reg;
}

void on_kernel_usb_audio_hotplug(bool added, StringRef device_id) noexcept {
    StaticArray<UsbAudioBackendContext*, 16> snapshot{};
    usize snap_count = 0u;
    {
        HotplugRegistry& reg = hotplug_registry();
        LockGuard<Mutex> guard(reg.mu);
        snap_count = reg.count;
        for (usize i = 0u; i < snap_count; ++i) {
            snapshot[i] = reg.contexts[i];
        }
    }
    const DeviceEvent ev = added ? DeviceEvent::Added
                                 : DeviceEvent::Removed;
    for (usize i = 0u; i < snap_count; ++i) {
        UsbAudioBackendContext* ctx = snapshot[i];
        if (!ctx) continue;
        LockGuard<Mutex> lk(ctx->cb_mutex);
        if (ctx->change_cb) {
            ctx->change_cb(ev, device_id);
        }
    }
}

void register_hotplug_context(UsbAudioBackendContext* ctx) noexcept {
    HotplugRegistry& reg = hotplug_registry();
    bool install_now = false;
    {
        LockGuard<Mutex> guard(reg.mu);
        if (reg.count < reg.contexts.size()) {
            reg.contexts[reg.count++] = ctx;
        }
        if (!reg.listener_installed) {
            reg.listener_installed = true;
            install_now = true;
        }
    }
    if (install_now) {
        cmdeck::usb_audio_set_hotplug_listener(&on_kernel_usb_audio_hotplug);
    }
}

void unregister_hotplug_context(UsbAudioBackendContext* ctx) noexcept {
    HotplugRegistry& reg = hotplug_registry();
    LockGuard<Mutex> guard(reg.mu);
    usize w = 0u;
    for (usize i = 0u; i < reg.count; ++i) {
        if (reg.contexts[i] != ctx) {
            reg.contexts[w++] = reg.contexts[i];
        }
    }
    reg.count = w;
}

[[nodiscard]] u32 map_pcm_format_mask(const cmdeck::UsbAudioTopology* topo) noexcept {
    if (!topo) {
        return sample_format_bit(SampleFormat::I16) |
               sample_format_bit(SampleFormat::I24) |
               sample_format_bit(SampleFormat::I32) |
               sample_format_bit(SampleFormat::F32);
    }
    u32 mask = 0u;
    for (usize i = 0u; i < topo->format_count; ++i) {
        switch (topo->formats[i].format) {
        case cmdeck::UsbAudioPcmFormat::U8:
            mask |= sample_format_bit(SampleFormat::U8);
            break;
        case cmdeck::UsbAudioPcmFormat::S8:
            mask |= sample_format_bit(SampleFormat::I8);
            break;
        case cmdeck::UsbAudioPcmFormat::S16Le:
            mask |= sample_format_bit(SampleFormat::I16);
            break;
        case cmdeck::UsbAudioPcmFormat::S24Le3:
        case cmdeck::UsbAudioPcmFormat::S24In32Le:
            mask |= sample_format_bit(SampleFormat::I24) | sample_format_bit(SampleFormat::I32);
            break;
        case cmdeck::UsbAudioPcmFormat::S32Le:
            mask |= sample_format_bit(SampleFormat::I32);
            break;
        case cmdeck::UsbAudioPcmFormat::F32Le:
            mask |= sample_format_bit(SampleFormat::F32);
            break;
        case cmdeck::UsbAudioPcmFormat::Unknown:
            break;
        }
    }
    if (mask == 0u) {
        mask = sample_format_bit(SampleFormat::I16) | sample_format_bit(SampleFormat::F32);
    }
    return mask;
}

struct UsbAudioBackendStream {
    Allocator* alloc = nullptr;
    StreamRuntime* rt = nullptr;
    Arc<cmdeck::UsbAudioDevice> dev{};
    u32 max_pkt_frames = 256u;
    bool use_f64 = false;

    PlanarF32Buffer in_f32{};
    PlanarF32Buffer out_f32{};
    PlanarFifo duplex_fifo_f32{};

    PlanarF64Buffer in_f64{};
    PlanarF64Buffer out_f64{};
    PlanarF64Fifo duplex_fifo_f64{};

    Atomic<bool> stop_flag{false};
    Thread worker{};
};

[[nodiscard]] Arc<cmdeck::UsbAudioDevice> resolve_usb_device(StringRef id, bool need_input) noexcept {
    if (!id.empty()) {
        Arc<cmdeck::UsbAudioDevice> by_id = cmdeck::usb_audio_find_device(id);
        if (by_id && by_id->is_initialized() && !by_id->is_disconnected()) {
            const u32 ch = need_input ? by_id->max_input_channels() : by_id->max_output_channels();
            if (ch > 0u) return by_id;
        }
        // Also match by human-readable display name.
        const usize n = cmdeck::usb_audio_device_count();
        for (usize i = 0u; i < n; ++i) {
            Arc<cmdeck::UsbAudioDevice> d = cmdeck::usb_audio_device_at(i);
            if (!d || !d->is_initialized() || d->is_disconnected()) continue;
            const u32 ch = need_input ? d->max_input_channels() : d->max_output_channels();
            if (ch > 0u && d->display_name() == id) {
                return d;
            }
        }
        return {};
    }

    const usize n = cmdeck::usb_audio_device_count();
    for (usize i = 0u; i < n; ++i) {
        Arc<cmdeck::UsbAudioDevice> d = cmdeck::usb_audio_device_at(i);
        if (!d || !d->is_initialized() || d->is_disconnected()) continue;
        const u32 ch = need_input ? d->max_input_channels() : d->max_output_channels();
        if (ch > 0u) return d;
    }
    return {};
}

[[nodiscard]] StreamStatus translate_pump_status(const cmdeck::UsbAudioPumpStatus& pst) noexcept {
    StreamStatus st = StreamStatus::None;
    if (pst.input_overflow) st = st | StreamStatus::InputOverflow;
    if (pst.output_underflow) st = st | StreamStatus::OutputUnderflow;
    if (pst.clock_drift) st = st | StreamStatus::ClockDrift;
    if (pst.device_error) st = st | StreamStatus::DeviceLost;
    return st;
}

void run_usbaudio_pump(UsbAudioBackendStream* s) noexcept {
    if (cmdeck::sched_is_active()) {
        cmdeck::sched_set_current_priority(cmdeck::SchedPriority::RealTime);
    }

    cmdeck::UsbAudioDevice* dev = s->dev.get();
    StreamRuntime* rt = s->rt;
    const u32 in_ch = rt->input_channels;
    const u32 out_ch = rt->output_channels;
    cmdeck::XhciController* xhci = dev ? dev->controller() : nullptr;
    u32 seen_irq_seq = xhci ? xhci->current_irq_seq() : 0u;

    while (!s->stop_flag.load(MemoryOrder::Acquire)) {
        if (!dev || dev->is_disconnected()) {
            rt->notify_error(Error(ErrorCode::IoError), StreamStatus::DeviceLost);
            rt->state.store(StreamState::Stopped, MemoryOrder::Release);
            s->stop_flag.store(true, MemoryOrder::Release);
            break;
        }
        xhci = dev->controller();
        if (xhci) {
            seen_irq_seq = xhci->current_irq_seq();
        }

        cmdeck::UsbAudioPumpStatus pst{};
        dev->service_feedback_and_clock_capture(pst);
        bool did_work = false;
        bool stop_requested = false;

        if (in_ch > 0u && out_ch == 0u) {
            // Capture-only stream.
            for (u32 iter = 0u; iter < 16u && !s->stop_flag.load(MemoryOrder::Acquire); ++iter) {
                pst.in_frames = 0u;
                const bool got = s->use_f64
                    ? dev->poll_completed_in(nullptr, s->in_f64.planes, in_ch, s->max_pkt_frames, pst)
                    : dev->poll_completed_in(s->in_f32.planes, nullptr, in_ch, s->max_pkt_frames, pst);
                if (!got) break;
                did_work = true;
                if (pst.in_frames == 0u) continue;
                const StreamStatus st = translate_pump_status(pst);
                const CallbackResult res = s->use_f64
                    ? rt->process_hardware_f64_planar(s->in_f64.planes, nullptr, pst.in_frames, st, monotonic_ns())
                    : rt->process_hardware_f32_planar(s->in_f32.planes, nullptr, pst.in_frames, st, monotonic_ns());
                pst.input_overflow = false;
                pst.clock_drift = false;
                if (res != CallbackResult::Continue) {
                    stop_requested = true;
                    break;
                }
            }
        } else if (out_ch > 0u && in_ch == 0u) {
            // Playback-only stream.
            for (u32 iter = 0u; iter < 16u && !s->stop_flag.load(MemoryOrder::Acquire); ++iter) {
                u32 frames = dev->next_out_slot_frames(pst);
                if (frames == 0u) break;
                if (frames > s->max_pkt_frames) frames = s->max_pkt_frames;
                did_work = true;
                const StreamStatus st = translate_pump_status(pst);
                const CallbackResult res = s->use_f64
                    ? rt->process_hardware_f64_planar(nullptr, s->out_f64.planes, frames, st, monotonic_ns())
                    : rt->process_hardware_f32_planar(nullptr, s->out_f32.planes, frames, st, monotonic_ns());
                pst.output_underflow = false;
                pst.clock_drift = false;
                const bool sub_ok = s->use_f64
                    ? dev->submit_out_slot(nullptr, s->out_f64.planes, out_ch, frames, pst)
                    : dev->submit_out_slot(s->out_f32.planes, nullptr, out_ch, frames, pst);
                if (!sub_ok || res != CallbackResult::Continue) {
                    if (res != CallbackResult::Continue) stop_requested = true;
                    break;
                }
            }
        } else if (in_ch > 0u && out_ch > 0u) {
            // Full-duplex synchronized capture + playback stream.
            for (u32 iter = 0u; iter < 16u && !s->stop_flag.load(MemoryOrder::Acquire); ++iter) {
                pst.in_frames = 0u;
                const bool got = s->use_f64
                    ? dev->poll_completed_in(nullptr, s->in_f64.planes, in_ch, s->max_pkt_frames, pst)
                    : dev->poll_completed_in(s->in_f32.planes, nullptr, in_ch, s->max_pkt_frames, pst);
                if (!got) break;
                did_work = true;
                if (pst.in_frames == 0u) continue;
                if (s->use_f64) {
                    if (s->duplex_fifo_f64.space() < pst.in_frames) {
                        const u32 drop = pst.in_frames - s->duplex_fifo_f64.space();
                        keel::discard(s->duplex_fifo_f64.pop(nullptr, drop));
                        pst.input_overflow = true;
                    }
                    keel::discard(s->duplex_fifo_f64.push(s->in_f64.planes, pst.in_frames));
                } else {
                    if (s->duplex_fifo_f32.space() < pst.in_frames) {
                        const u32 drop = pst.in_frames - s->duplex_fifo_f32.space();
                        keel::discard(s->duplex_fifo_f32.pop(nullptr, drop));
                        pst.input_overflow = true;
                    }
                    keel::discard(s->duplex_fifo_f32.push(s->in_f32.planes, pst.in_frames));
                }
            }

            for (u32 iter = 0u; iter < 16u && !s->stop_flag.load(MemoryOrder::Acquire); ++iter) {
                u32 frames = dev->next_out_slot_frames(pst);
                if (frames == 0u) break;
                if (frames > s->max_pkt_frames) frames = s->max_pkt_frames;
                did_work = true;

                CallbackResult res = CallbackResult::Continue;
                bool sub_ok = false;
                const StreamStatus st = translate_pump_status(pst);
                pst.input_overflow = false;
                pst.output_underflow = false;
                pst.clock_drift = false;

                if (s->use_f64) {
                    s->in_f64.clear();
                    keel::discard(s->duplex_fifo_f64.pop(s->in_f64.planes, frames));
                    res = rt->process_hardware_f64_planar(
                        s->in_f64.planes, s->out_f64.planes, frames, st, monotonic_ns());
                    sub_ok = dev->submit_out_slot(nullptr, s->out_f64.planes, out_ch, frames, pst);
                } else {
                    s->in_f32.clear();
                    keel::discard(s->duplex_fifo_f32.pop(s->in_f32.planes, frames));
                    res = rt->process_hardware_f32_planar(
                        s->in_f32.planes, s->out_f32.planes, frames, st, monotonic_ns());
                    sub_ok = dev->submit_out_slot(s->out_f32.planes, nullptr, out_ch, frames, pst);
                }

                if (!sub_ok || res != CallbackResult::Continue) {
                    if (res != CallbackResult::Continue) stop_requested = true;
                    break;
                }
            }
        }

        if (pst.device_error || dev->is_disconnected()) {
            rt->notify_error(Error(ErrorCode::IoError), StreamStatus::DeviceLost);
            rt->state.store(StreamState::Stopped, MemoryOrder::Release);
            s->stop_flag.store(true, MemoryOrder::Release);
            break;
        }
        if (stop_requested) {
            rt->state.store(StreamState::Stopped, MemoryOrder::Release);
            s->stop_flag.store(true, MemoryOrder::Release);
            break;
        }
        if (!did_work) {
            if (xhci) {
                xhci->wait_for_event(seen_irq_seq, 250000ULL);
            } else {
                sleep_us(250u);
            }
        }
    }
}

Result<void*> usbaudio_create_context(Allocator* alloc) {
    Allocator* a = alloc ? alloc : default_allocator();
    void* mem = a->try_alloc_bytes(sizeof(UsbAudioBackendContext), alignof(UsbAudioBackendContext));
    if (!mem) return Error(ErrorCode::Overflow);
    UsbAudioBackendContext* ctx = new (mem) UsbAudioBackendContext{};
    ctx->alloc = a;
    register_hotplug_context(ctx);
    return static_cast<void*>(ctx);
}

void usbaudio_destroy_context(void* raw_ctx, Allocator* alloc) {
    if (!raw_ctx) return;
    UsbAudioBackendContext* ctx = static_cast<UsbAudioBackendContext*>(raw_ctx);
    unregister_hotplug_context(ctx);
    Allocator* a = alloc ? alloc : (ctx->alloc ? ctx->alloc : default_allocator());
    ctx->~UsbAudioBackendContext();
    a->free_bytes(ctx, sizeof(UsbAudioBackendContext), alignof(UsbAudioBackendContext));
}

Result<Array<DeviceInfo>> usbaudio_enumerate_devices(void* /*raw_ctx*/, Allocator* alloc) {
    Allocator* a = alloc ? alloc : default_allocator();
    Array<DeviceInfo> out(a);
    const usize count = cmdeck::usb_audio_device_count();
    bool assigned_def_in = false;
    bool assigned_def_out = false;

    for (usize i = 0u; i < count; ++i) {
        Arc<cmdeck::UsbAudioDevice> dev = cmdeck::usb_audio_device_at(i);
        if (!dev || !dev->is_initialized() || dev->is_disconnected()) continue;

        DeviceInfo info{};
        info.id = String::from(dev->device_id(), a);
        info.name = String::from(dev->display_name(), a);
        info.backend = Backend::UsbAudio;
        info.input_channels = dev->max_input_channels();
        info.output_channels = dev->max_output_channels();
        info.duplex_channels = min(info.input_channels, info.output_channels);
        if (!assigned_def_in && info.input_channels > 0u) {
            info.is_default_input = true;
            assigned_def_in = true;
        }
        if (!assigned_def_out && info.output_channels > 0u) {
            info.is_default_output = true;
            assigned_def_out = true;
        }
        info.supports_exclusive = true;
        info.supports_loopback = false;
        info.min_buffer_frames = 32u;
        info.max_buffer_frames = 4096u;
        info.preferred_buffer_frames = 256u;
        info.native_formats_mask = map_pcm_format_mask(dev->topology());

        StaticArray<u32, cmdeck::kUsbAudioMaxRates> rates{};
        const usize n_rates = dev->collect_sample_rates(rates.as_mut_ref());
        bool has_48k = false;
        bool has_44k1 = false;
        for (usize r = 0u; r < n_rates; ++r) {
            info.sample_rates.push_back(rates[r]);
            if (rates[r] == 48000u) has_48k = true;
            if (rates[r] == 44100u) has_44k1 = true;
        }
        if (has_48k) {
            info.preferred_sample_rate = 48000u;
        } else if (has_44k1) {
            info.preferred_sample_rate = 44100u;
        } else if (n_rates > 0u) {
            info.preferred_sample_rate = rates[0];
        } else {
            info.preferred_sample_rate = 48000u;
        }

        info.input_channel_info = Array<ChannelInfo>(a);
        info.input_channel_info.reserve(info.input_channels);
        for (u32 c = 0u; c < info.input_channels; ++c) {
            ChannelInfo ci{};
            ci.index = c;
            ci.group = c / 8u;
            ci.is_input = true;
            const StringRef custom = dev->channel_name(true, c, info.input_channels);
            ci.name = custom.empty() ? format_alloc(a, "USB In {}", c + 1u) : String::from(custom, a);
            info.input_channel_info.push_back(move(ci));
        }

        info.output_channel_info = Array<ChannelInfo>(a);
        info.output_channel_info.reserve(info.output_channels);
        for (u32 c = 0u; c < info.output_channels; ++c) {
            ChannelInfo ci{};
            ci.index = c;
            ci.group = c / 8u;
            ci.is_input = false;
            const StringRef custom = dev->channel_name(false, c, info.output_channels);
            ci.name = custom.empty() ? format_alloc(a, "USB Out {}", c + 1u) : String::from(custom, a);
            info.output_channel_info.push_back(move(ci));
        }

        out.push_back(move(info));
    }
    return out;
}

Error usbaudio_set_device_change_callback(void* raw_ctx, DeviceChangeCallback cb) {
    if (!raw_ctx) return Error(ErrorCode::InvalidArgument);
    UsbAudioBackendContext* ctx = static_cast<UsbAudioBackendContext*>(raw_ctx);
    LockGuard<Mutex> lock(ctx->cb_mutex);
    ctx->change_cb = move(cb);
    return Error::ok();
}

Result<void*> usbaudio_open_stream(void* /*raw_ctx*/, StreamRuntime* rt, const StreamConfig& cfg) {
    if (!rt) return Error(ErrorCode::InvalidArgument);
    if (cfg.input.loopback) {
        return Error(ErrorCode::NotSupported);
    }

    Arc<cmdeck::UsbAudioDevice> in_dev{};
    Arc<cmdeck::UsbAudioDevice> out_dev{};
    if (cfg.input.channels > 0u) {
        in_dev = resolve_usb_device(cfg.input.device_id, true);
        if (!in_dev) return Error(ErrorCode::NotFound);
        if (cfg.input.first_channel + cfg.input.channels > in_dev->max_input_channels()) {
            return Error(ErrorCode::OutOfRange);
        }
    }
    if (cfg.output.channels > 0u) {
        out_dev = resolve_usb_device(cfg.output.device_id, false);
        if (!out_dev) return Error(ErrorCode::NotFound);
        if (cfg.output.first_channel + cfg.output.channels > out_dev->max_output_channels()) {
            return Error(ErrorCode::OutOfRange);
        }
    }
    if (in_dev && out_dev && in_dev.get() != out_dev.get()) {
        return Error(ErrorCode::NotSupported);
    }
    Arc<cmdeck::UsbAudioDevice> dev = out_dev ? move(out_dev) : move(in_dev);
    if (!dev) return Error(ErrorCode::InvalidArgument);

    cmdeck::UsbAudioStreamConfig ucfg{};
    ucfg.sample_rate = cfg.sample_rate;
    ucfg.input_channels = cfg.input.channels;
    ucfg.input_first_channel = cfg.input.first_channel;
    ucfg.output_channels = cfg.output.channels;
    ucfg.output_first_channel = cfg.output.first_channel;
    ucfg.prefer_high_precision = true;

    const Error oerr = dev->open_stream(ucfg);
    if (oerr.is_err()) {
        return oerr;
    }

    const u32 max_in_pkt = dev->max_frames_per_packet(true);
    const u32 max_out_pkt = dev->max_frames_per_packet(false);
    const u32 max_pkt = max(max(max_in_pkt, max_out_pkt), 64u);
    const u32 max_step = max(max_pkt * 4u, max(cfg.buffer_frames * 2u, 512u));

    if (!rt->prepare_buffers(max_step)) {
        dev->close_stream();
        return Error(ErrorCode::Overflow);
    }

    rt->input_latency_frames.store(
        cfg.input.channels > 0u ? (dev->target_queue_frames(true) + cfg.buffer_frames) : 0u,
        MemoryOrder::Relaxed);
    rt->output_latency_frames.store(
        cfg.output.channels > 0u ? (dev->target_queue_frames(false) + cfg.buffer_frames) : 0u,
        MemoryOrder::Relaxed);

    Allocator* alloc = rt->alloc ? rt->alloc : default_allocator();
    void* mem = alloc->try_alloc_bytes(sizeof(UsbAudioBackendStream), alignof(UsbAudioBackendStream));
    if (!mem) {
        dev->close_stream();
        return Error(ErrorCode::Overflow);
    }

    UsbAudioBackendStream* s = new (mem) UsbAudioBackendStream{};
    s->alloc = alloc;
    s->rt = rt;
    s->dev = move(dev);
    s->max_pkt_frames = max_pkt;
    s->use_f64 = rt->wants_f64_pipeline();

    const u32 fifo_cap = max(s->dev->target_queue_frames(true) * 4u, max_pkt * 32u);
    bool alloc_ok = true;
    if (s->use_f64) {
        if (cfg.input.channels > 0u) {
            alloc_ok = alloc_ok && s->in_f64.init(cfg.input.channels, max_pkt, alloc);
        }
        if (cfg.output.channels > 0u) {
            alloc_ok = alloc_ok && s->out_f64.init(cfg.output.channels, max_pkt, alloc);
        }
        if (cfg.input.channels > 0u && cfg.output.channels > 0u) {
            alloc_ok = alloc_ok && s->duplex_fifo_f64.init(cfg.input.channels, fifo_cap, alloc);
        }
    } else {
        if (cfg.input.channels > 0u) {
            alloc_ok = alloc_ok && s->in_f32.init(cfg.input.channels, max_pkt, alloc);
        }
        if (cfg.output.channels > 0u) {
            alloc_ok = alloc_ok && s->out_f32.init(cfg.output.channels, max_pkt, alloc);
        }
        if (cfg.input.channels > 0u && cfg.output.channels > 0u) {
            alloc_ok = alloc_ok && s->duplex_fifo_f32.init(cfg.input.channels, fifo_cap, alloc);
        }
    }

    if (!alloc_ok) {
        if (s->dev) {
            s->dev->close_stream();
        }
        s->~UsbAudioBackendStream();
        alloc->free_bytes(s, sizeof(UsbAudioBackendStream), alignof(UsbAudioBackendStream));
        return Error(ErrorCode::Overflow);
    }

    return static_cast<void*>(s);
}

Error usbaudio_start_stream(void* raw_stream) {
    if (!raw_stream) return Error(ErrorCode::InvalidArgument);
    UsbAudioBackendStream* s = static_cast<UsbAudioBackendStream*>(raw_stream);
    if (!s->dev || s->dev->is_disconnected()) {
        return Error(ErrorCode::IoError);
    }

    s->rt->reset_rt_state();
    s->duplex_fifo_f32.clear();
    s->duplex_fifo_f64.clear();
    s->stop_flag.store(false, MemoryOrder::Release);

    const Error serr = s->dev->start_stream();
    if (serr.is_err()) {
        s->rt->state.store(StreamState::Stopped, MemoryOrder::Release);
        return serr;
    }

    s->rt->state.store(StreamState::Running, MemoryOrder::Release);
    auto thread_res = Thread::spawn(
        [s]() { run_usbaudio_pump(s); },
        "usb_audio_rt",
        s->alloc);
    if (thread_res.is_err()) {
        s->dev->stop_stream();
        s->rt->state.store(StreamState::Stopped, MemoryOrder::Release);
        return thread_res.error();
    }
    s->worker = move(thread_res.value());
    return Error::ok();
}

Error usbaudio_stop_stream(void* raw_stream) {
    if (!raw_stream) return Error(ErrorCode::InvalidArgument);
    UsbAudioBackendStream* s = static_cast<UsbAudioBackendStream*>(raw_stream);
    s->rt->state.store(StreamState::Stopping, MemoryOrder::Release);
    s->stop_flag.store(true, MemoryOrder::Release);
    if (s->dev) {
        if (cmdeck::XhciController* xhci = s->dev->controller()) {
            xhci->wake_event_waiters();
        }
    }
    if (s->worker.joinable()) {
        s->worker.join();
    }
    if (s->dev) {
        s->dev->stop_stream();
    }
    s->rt->state.store(StreamState::Stopped, MemoryOrder::Release);
    return Error::ok();
}

Error usbaudio_abort_stream(void* raw_stream) {
    return usbaudio_stop_stream(raw_stream);
}

void usbaudio_close_stream(void* raw_stream, Allocator* alloc) {
    if (!raw_stream) return;
    UsbAudioBackendStream* s = static_cast<UsbAudioBackendStream*>(raw_stream);
    keel::discard(usbaudio_stop_stream(s));
    if (s->dev) {
        s->dev->close_stream();
        s->dev.reset();
    }
    Allocator* a = alloc ? alloc : (s->alloc ? s->alloc : default_allocator());
    s->~UsbAudioBackendStream();
    a->free_bytes(s, sizeof(UsbAudioBackendStream), alignof(UsbAudioBackendStream));
}

constexpr BackendOps kUsbAudioBackendOps = {
    Backend::UsbAudio,
    &usbaudio_create_context,
    &usbaudio_destroy_context,
    &usbaudio_enumerate_devices,
    &usbaudio_set_device_change_callback,
    nullptr,
    &usbaudio_open_stream,
    &usbaudio_start_stream,
    &usbaudio_stop_stream,
    &usbaudio_abort_stream,
    &usbaudio_close_stream,
    nullptr,
};

} // namespace

const BackendOps* get_usbaudio_backend() noexcept {
    return &kUsbAudioBackendOps;
}

} // namespace keel::audiodevice::detail

#endif // KEEL_FREESTANDING && CMDECK_DRIVERS_HAS_KEEL_AUDIODEVICE
