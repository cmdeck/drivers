#include "cmdeck/drivers/usb_audio_adapter.h"

namespace cmdeck {
using namespace keel;

#if defined(KEEL_FREESTANDING)

Error UsbAudioDriverAdapter::init(Arc<UsbAudioDevice> dev) noexcept {
    shutdown();
    if (!dev || !dev->is_initialized() || dev->max_output_channels() == 0u) {
        return Error{ErrorCode::NotSupported, 0};
    }

    const u32 out_ch = (dev->max_output_channels() >= 2u) ? 2u : 1u;
    const u32 in_ch = (dev->max_input_channels() >= 2u) ? 2u : dev->max_input_channels();

    StaticArray<u32, kUsbAudioMaxRates> rates{};
    const usize rate_count = dev->collect_sample_rates(rates.as_mut_ref());
    static constexpr u32 kPreferredRates[3] = {48000u, 44100u, 96000u};

    u32 chosen_rate = (rate_count > 0u) ? rates[0] : 48000u;
    for (u32 pref : kPreferredRates) {
        bool hit = false;
        for (usize i = 0u; i < rate_count; ++i) {
            if (rates[i] == pref) {
                chosen_rate = pref;
                hit = true;
                break;
            }
        }
        if (hit) break;
    }

    // Leave the USB Audio stream closed while idle so user/pro-audio streams
    // (keel::audiodevice / numkit::audio) can open the device at arbitrary rates & channel counts.
    m_dev = keel::move(dev);
    m_sample_rate = chosen_rate;
    m_out_ch = out_ch;
    m_in_ch = in_ch;
    m_pb_head = 0u;
    m_pb_tail = 0u;
    m_pb_count = 0u;
    m_cap_head = 0u;
    m_cap_tail = 0u;
    m_cap_count = 0u;
    m_running = false;
    m_initialized = true;
    return Error::ok();
}

void UsbAudioDriverAdapter::shutdown() noexcept {
    stop();
    m_dev.reset();
    m_out_ch = 0u;
    m_in_ch = 0u;
    m_pb_head = 0u;
    m_pb_tail = 0u;
    m_pb_count = 0u;
    m_cap_head = 0u;
    m_cap_tail = 0u;
    m_cap_count = 0u;
    m_initialized = false;
}

Error UsbAudioDriverAdapter::start() noexcept {
    Arc<UsbAudioDevice> dev{};
    u32 rate = 48000u;
    u32 out_ch = 0u;
    u32 in_ch = 0u;
    {
        IrqSpinLockGuard guard(m_lock);
        if (!m_initialized || !m_dev) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
        if (m_running) return Error::ok();
        dev = m_dev;
        rate = m_sample_rate;
        out_ch = m_out_ch;
        in_ch = m_in_ch;
    }

    UsbAudioStreamConfig cfg{};
    cfg.sample_rate = rate;
    cfg.output_channels = out_ch;
    cfg.output_first_channel = 0u;
    cfg.input_channels = in_ch;
    cfg.input_first_channel = 0u;
    cfg.prefer_high_precision = true;

    Error open_err = dev->open_stream(cfg);
    u32 active_in = in_ch;
    if (open_err.is_err() && in_ch > 0u) {
        cfg.input_channels = 0u;
        open_err = dev->open_stream(cfg);
        active_in = 0u;
    }
    if (open_err.is_err()) {
        return open_err;
    }

    const Error start_err = dev->start_stream();
    if (start_err.is_err()) {
        dev->close_stream();
        return start_err;
    }

    {
        IrqSpinLockGuard guard(m_lock);
        m_in_ch = active_in;
        m_running = true;
    }
    return Error::ok();
}

void UsbAudioDriverAdapter::stop() noexcept {
    Arc<UsbAudioDevice> dev{};
    {
        IrqSpinLockGuard guard(m_lock);
        if (!m_running) return;
        m_running = false;
        dev = m_dev;
    }
    if (dev) {
        dev->close_stream();
    }
}

usize UsbAudioDriverAdapter::write_playback_f32(ArrayRef<f32> interleaved_samples) noexcept {
    if (!m_initialized || interleaved_samples.empty()) return 0u;
    const usize frames_in = interleaved_samples.size() / kChannels;
    usize accepted = 0u;
    {
        IrqSpinLockGuard guard(m_lock);
        const usize free_frames = kRingFrames - m_pb_count;
        accepted = (frames_in < free_frames) ? frames_in : free_frames;
        for (usize f = 0u; f < accepted; ++f) {
            const usize slot = m_pb_tail * kChannels;
            m_pb_ring[slot + 0u] = interleaved_samples[f * kChannels + 0u];
            m_pb_ring[slot + 1u] = interleaved_samples[f * kChannels + 1u];
            m_pb_tail = (m_pb_tail + 1u) % kRingFrames;
            ++m_pb_count;
        }
    }
    poll_service();
    return accepted;
}

usize UsbAudioDriverAdapter::read_capture_f32(MutArrayRef<f32> interleaved_samples) noexcept {
    if (!m_initialized || m_in_ch == 0u || interleaved_samples.empty()) return 0u;
    poll_service();
    const usize frames_cap = interleaved_samples.size() / kChannels;
    IrqSpinLockGuard guard(m_lock);
    const usize to_read = (frames_cap < m_cap_count) ? frames_cap : m_cap_count;
    for (usize f = 0u; f < to_read; ++f) {
        const usize slot = m_cap_head * kChannels;
        interleaved_samples[f * kChannels + 0u] = m_cap_ring[slot + 0u];
        interleaved_samples[f * kChannels + 1u] = m_cap_ring[slot + 1u];
        m_cap_head = (m_cap_head + 1u) % kRingFrames;
        --m_cap_count;
    }
    return to_read;
}

void UsbAudioDriverAdapter::poll_service() noexcept {
    if (!m_initialized || !m_running || !m_dev) return;
    if (m_dev->is_disconnected()) {
        m_running = false;
        return;
    }

    UsbAudioPumpStatus st{};
    m_dev->service_feedback_and_clock_capture(st);

    // Zero-allocation planar scratch buffers for isochronous packet pumping.
    StaticArray<f32, kPktScratchFrames> p0{};
    StaticArray<f32, kPktScratchFrames> p1{};
    f32* out_planes[2] = {p0.data(), p1.data()};

    for (u32 iter = 0u; iter < 8u; ++iter) {
        u32 frames = m_dev->next_out_slot_frames(st);
        if (frames == 0u) break;
        if (frames > kPktScratchFrames) {
            frames = as<u32>(kPktScratchFrames);
        }
        {
            IrqSpinLockGuard guard(m_lock);
            for (u32 f = 0u; f < frames; ++f) {
                if (m_pb_count > 0u) {
                    const usize slot = m_pb_head * kChannels;
                    p0[f] = m_pb_ring[slot + 0u];
                    p1[f] = m_pb_ring[slot + 1u];
                    m_pb_head = (m_pb_head + 1u) % kRingFrames;
                    --m_pb_count;
                } else {
                    p0[f] = 0.0f;
                    p1[f] = 0.0f;
                }
            }
        }
        const f32* const_planes[2] = {out_planes[0], out_planes[1]};
        if (!m_dev->submit_out_slot(const_planes, nullptr, m_out_ch, frames, st)) {
            break;
        }
    }

    if (m_in_ch > 0u) {
        f32* in_planes[2] = {p0.data(), p1.data()};
        for (u32 iter = 0u; iter < 8u; ++iter) {
            st.in_frames = 0u;
            if (!m_dev->poll_completed_in(in_planes, nullptr, m_in_ch, as<u32>(kPktScratchFrames), st)) {
                break;
            }
            if (st.in_frames == 0u) continue;
            IrqSpinLockGuard guard(m_lock);
            for (u32 f = 0u; f < st.in_frames; ++f) {
                if (m_cap_count >= kRingFrames) break;
                const usize slot = m_cap_tail * kChannels;
                m_cap_ring[slot + 0u] = p0[f];
                m_cap_ring[slot + 1u] = (m_in_ch >= 2u) ? p1[f] : p0[f];
                m_cap_tail = (m_cap_tail + 1u) % kRingFrames;
                ++m_cap_count;
            }
        }
    }
}

#endif // KEEL_FREESTANDING

} // namespace cmdeck
