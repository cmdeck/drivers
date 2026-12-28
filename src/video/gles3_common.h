#pragma once
#include "cmdeck/abi/prelude.h"

#include "keel/array.h"
#include "cmdeck/kernel/gpu_ir.h"
#include "cmdeck/kernel/page_alloc.h"
#include "keel/core.h"
#include "keel/hash_map.h"
#include "keel/memory.h"
#include "keel/optional.h"
#include "keel/string.h"

namespace cmdeck::gles3_detail {
using keel::u8;
using keel::u16;
using keel::u32;
using keel::u64;
using keel::i8;
using keel::i16;
using keel::i32;
using keel::i64;
using keel::f32;
using keel::f64;
using keel::usize;
using keel::as;
using keel::min;
using keel::max;
using keel::clamp;
using keel::discard;
using keel::move;
using keel::mem_copy;
using keel::mem_zero;
using keel::mem_cmp;
using keel::mem_set;
using keel::ByteRef;
using keel::MutByteRef;
using keel::ArrayRef;
using keel::MutArrayRef;
using keel::StringRef;
using keel::String;
using keel::Array;
using keel::HashMap;
using keel::Optional;
using keel::kNullOpt;
using keel::kInvalidIndex;

constexpr u32 kGlDepthBit = 0x00000100u;
constexpr u32 kGlStencilBit = 0x00000400u;
constexpr u32 kGlColorBit = 0x00004000u;
constexpr u32 kGlUnsignedByte = 0x1401u;
constexpr u32 kGlUnsignedShort = 0x1403u;
constexpr u32 kGlFloat = 0x1406u;
constexpr u32 kGlBlend = 0x0BE2u;
constexpr u32 kGlScissorTest = 0x0C11u;
constexpr u32 kGlDepthTest = 0x0B71u;
constexpr u32 kGlStencilTest = 0x0B90u;
constexpr u32 kGlCompileStatus = 0x8B81u;
constexpr u32 kGlLinkStatus = 0x8B82u;
constexpr u32 kGlFragmentShader = 0x8B30u;
constexpr u32 kGlFramebufferComplete = 0x8CD5u;
constexpr u32 kGlFramebufferIncompleteAttachment = 0x8CD6u;
constexpr u32 kGlReadFramebuffer = 0x8CA8u;
constexpr u32 kGlDrawFramebuffer = 0x8CA9u;
constexpr u32 kGlColorAttachment0 = 0x8CE0u;
constexpr u32 kGlDepthStencilAttachment = 0x821Au;
constexpr u32 kGlStencilAttachment = 0x8D20u;
constexpr u32 kGlTexture0 = 0x84C0u;
constexpr u32 kGlArrayBuffer = 0x8892u;
constexpr u32 kGlElementArrayBuffer = 0x8893u;
constexpr u32 kGlVendor = 0x1F00u;
constexpr u32 kGlRenderer = 0x1F01u;
constexpr u32 kGlVersion = 0x1F02u;
constexpr u32 kGlStencilBits = 0x0D57u;
constexpr u32 kGlR8 = 0x8229u;
constexpr u32 kGlRg8 = 0x822Bu;
constexpr u32 kGlR32f = 0x822Eu;
constexpr u32 kGlRgba16f = 0x881Au;
constexpr u32 kGlRgba32f = 0x8814u;
constexpr u32 kGlFormatRgb = 0x1907u;
constexpr u32 kGlNearest = 0x2600u;
constexpr u32 kGlClampToEdge = 0x812Fu;
constexpr u32 kGlTexMagFilter = 0x2800u;
constexpr u32 kGlTexMinFilter = 0x2801u;
constexpr u32 kGlTexWrapS = 0x2802u;
constexpr u32 kGlTexWrapT = 0x2803u;

inline constexpr usize kMaxUniformVec4Slots = 128u;
inline constexpr usize kMaxUniformFloats = kMaxUniformVec4Slots * 4u;

struct GlesUniformEntry {
    i32 vs_slot = -1;
    i32 fs_slot = -1;
    GpuIrBase base = GpuIrBase::Float;
    bool is_sampler = false;
};

struct StreamedBufEntry {
    u32 bid = 0u;
    u64 va = 0u;
    u32 sz = 0u;
};

/// Dynamic page-granularity first-fit GPU VA range allocator with coalescing.
class GpuVaRangeAllocator {
public:
    struct Span {
        u64 base = 0u;
        usize pages = 0u;
    };

    void init(u64 base_va, u64 limit_va) noexcept {
        m_free.clear();
        const u64 page_sz = as<u64>(kPageSize);
        const u64 aligned_base = (base_va + page_sz - 1u) & ~(page_sz - 1u);
        const u64 aligned_limit = limit_va & ~(page_sz - 1u);
        if (aligned_limit > aligned_base) {
            m_free.push_back(Span{aligned_base, as<usize>((aligned_limit - aligned_base) / page_sz)});
        }
    }

    void reset() noexcept {
        m_free.clear();
    }

    [[nodiscard]] Optional<u64> alloc_pages(usize page_count, usize align_pages = 1u) noexcept {
        if (page_count == 0u) return kNullOpt;
        const u64 page_sz = as<u64>(kPageSize);
        const u64 align_bytes = as<u64>((align_pages > 0u) ? align_pages : 1u) * page_sz;
        for (usize i = 0u; i < m_free.size(); ++i) {
            const Span s = m_free[i];
            const u64 aligned = (s.base + align_bytes - 1u) & ~(align_bytes - 1u);
            const usize lead = as<usize>((aligned - s.base) / page_sz);
            if (lead + page_count > s.pages) continue;
            const usize tail = s.pages - lead - page_count;
            if (lead == 0u && tail == 0u) {
                for (usize j = i + 1u; j < m_free.size(); ++j) m_free[j - 1u] = m_free[j];
                m_free.pop_back();
            } else if (lead == 0u) {
                m_free[i] = Span{aligned + as<u64>(page_count) * page_sz, tail};
            } else if (tail == 0u) {
                m_free[i] = Span{s.base, lead};
            } else {
                m_free[i] = Span{s.base, lead};
                m_free.push_back(Span{});
                for (usize j = m_free.size() - 1u; j > i + 1u; --j) m_free[j] = m_free[j - 1u];
                m_free[i + 1u] = Span{aligned + as<u64>(page_count) * page_sz, tail};
            }
            return aligned;
        }
        return kNullOpt;
    }

    void free_pages(u64 va, usize page_count) noexcept {
        if (page_count == 0u) return;
        const u64 page_sz = as<u64>(kPageSize);
        const u64 end_va = va + as<u64>(page_count) * page_sz;
        usize ins = 0u;
        while (ins < m_free.size() && m_free[ins].base < va) ++ins;
        m_free.push_back(Span{});
        for (usize j = m_free.size() - 1u; j > ins; --j) m_free[j] = m_free[j - 1u];
        m_free[ins] = Span{va, page_count};

        // Coalesce with next
        if (ins + 1u < m_free.size() && end_va == m_free[ins + 1u].base) {
            m_free[ins].pages += m_free[ins + 1u].pages;
            for (usize j = ins + 2u; j < m_free.size(); ++j) m_free[j - 1u] = m_free[j];
            m_free.pop_back();
        }
        // Coalesce with prev
        if (ins > 0u) {
            Span& prev = m_free[ins - 1u];
            if (prev.base + as<u64>(prev.pages) * page_sz == m_free[ins].base) {
                prev.pages += m_free[ins].pages;
                for (usize j = ins + 1u; j < m_free.size(); ++j) m_free[j - 1u] = m_free[j];
                m_free.pop_back();
            }
        }
    }

private:
    Array<Span> m_free{};
};

/// Chooses streaming VBO ring page count adaptively so both real hardware (large pool)
/// and tight host unit tests succeed with zero OOM failures.
[[nodiscard]] inline usize choose_vbo_ring_pages(usize free_pages, usize min_pages = 4u) noexcept {
    if (free_pages >= 4096u) return 256u; // 1 MiB
    if (free_pages >= 1024u) return 64u;  // 256 KiB
    if (free_pages >= 256u) return 16u;   // 64 KiB
    return (min_pages > 8u) ? 8u : min_pages;
}

/// Converts OpenGL bottom-left `glScissor(sc_x, sc_y, sc_w, sc_h)` to top-left surface coordinates
/// `[x0..x1) x [y0..y1)`. Returns false if the intersection with `[0..rt_w) x [0..rt_h)` is empty.
[[nodiscard]] inline bool compute_top_left_scissor(
    bool scissor_en,
    i32 sc_x, i32 sc_y, i32 sc_w, i32 sc_h,
    u32 rt_w, u32 rt_h,
    u32& out_x0, u32& out_y0, u32& out_x1, u32& out_y1
) noexcept {
    if (rt_w == 0u || rt_h == 0u) {
        out_x0 = out_y0 = out_x1 = out_y1 = 0u;
        return false;
    }
    if (!scissor_en) {
        out_x0 = 0u;
        out_y0 = 0u;
        out_x1 = rt_w;
        out_y1 = rt_h;
        return true;
    }
    if (sc_w <= 0 || sc_h <= 0) {
        out_x0 = out_y0 = out_x1 = out_y1 = 0u;
        return false;
    }
    const i64 rw = as<i64>(rt_w);
    const i64 rh = as<i64>(rt_h);
    auto clamp_i64 = [](i64 v, i64 lo, i64 hi) noexcept -> i64 {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    };
    const i64 x0 = clamp_i64(as<i64>(sc_x), 0, rw);
    const i64 x1 = clamp_i64(as<i64>(sc_x) + as<i64>(sc_w), 0, rw);
    const i64 top_y0 = rh - (as<i64>(sc_y) + as<i64>(sc_h));
    const i64 top_y1 = rh - as<i64>(sc_y);
    const i64 y0 = clamp_i64(top_y0, 0, rh);
    const i64 y1 = clamp_i64(top_y1, 0, rh);
    if (x1 <= x0 || y1 <= y0) {
        out_x0 = out_y0 = out_x1 = out_y1 = 0u;
        return false;
    }
    out_x0 = as<u32>(x0);
    out_y0 = as<u32>(y0);
    out_x1 = as<u32>(x1);
    out_y1 = as<u32>(y1);
    return true;
}

[[nodiscard]] inline u32 pack_bgra8(const f32 c[4]) noexcept {
    auto ch = [](f32 v) noexcept -> u32 {
        const f32 cl = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
        return as<u32>(cl * 255.0f + 0.5f) & 0xFFu;
    };
    return ch(c[2]) | (ch(c[1]) << 8u) | (ch(c[0]) << 16u) | (ch(c[3]) << 24u);
}

[[nodiscard]] inline u32 pack_rgba8(const f32 c[4]) noexcept {
    auto ch = [](f32 v) noexcept -> u32 {
        const f32 cl = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
        return as<u32>(cl * 255.0f + 0.5f) & 0xFFu;
    };
    return ch(c[0]) | (ch(c[1]) << 8u) | (ch(c[2]) << 16u) | (ch(c[3]) << 24u);
}

[[nodiscard]] inline u16 f32_to_f16_bits(f32 x) noexcept {
    u32 bits = 0u;
    mem_copy(&bits, &x, sizeof(u32));
    const u16 sign = as<u16>((bits >> 16u) & 0x8000u);
    const i32 exp = as<i32>((bits >> 23u) & 0xFFu) - 127 + 15;
    const u32 mant = bits & 0x007FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return as<u16>(sign | 0x7C00u);
    return as<u16>(sign | (as<u32>(exp) << 10u) | (mant >> 13u));
}

/// Clears a top-left rectangle `[x0..x1) x [y0..y1)` of a 1/2/4/8/16-BPP color target,
/// respecting `color_mask[4]` (`{R, G, B, A}`) and scanout BGRA8 vs FBO RGBA8 byte order.
inline void clear_color_rect(
    MutByteRef dst, u32 w, u32 h, u32 pitch, u32 bpp,
    u32 x0, u32 y0, u32 x1, u32 y1,
    const f32 clear_color[4],
    const u8 color_mask[4],
    bool is_bgra = true
) noexcept {
    if (dst.empty() || w == 0u || h == 0u || bpp == 0u || pitch < w * bpp) return;
    if (x1 > w) x1 = w;
    if (y1 > h) y1 = h;
    if (x1 <= x0 || y1 <= y0) return;

    const u64 max_bytes = as<u64>(dst.size());
    if (bpp == 4u) {
        const u32 px = is_bgra ? pack_bgra8(clear_color) : pack_rgba8(clear_color);
        const u32 wm = is_bgra
            ? ((color_mask[2] ? 0x000000FFu : 0u) | // B
               (color_mask[1] ? 0x0000FF00u : 0u) | // G
               (color_mask[0] ? 0x00FF0000u : 0u) | // R
               (color_mask[3] ? 0xFF000000u : 0u))  // A
            : ((color_mask[0] ? 0x000000FFu : 0u) | // R
               (color_mask[1] ? 0x0000FF00u : 0u) | // G
               (color_mask[2] ? 0x00FF0000u : 0u) | // B
               (color_mask[3] ? 0xFF000000u : 0u)); // A
        if (wm == 0u) return;
        for (u32 y = y0; y < y1; ++y) {
            const u64 row_off = as<u64>(y) * as<u64>(pitch);
            if (row_off + as<u64>(x1) * 4u > max_bytes) break;
            u32* row = reinterpret_cast<u32*>(dst.data() + as<usize>(row_off));
            if (wm == 0xFFFFFFFFu) {
                for (u32 x = x0; x < x1; ++x) row[x] = px;
            } else {
                const u32 src_masked = px & wm;
                const u32 keep_mask = ~wm;
                for (u32 x = x0; x < x1; ++x) row[x] = (row[x] & keep_mask) | src_masked;
            }
        }
        return;
    }

    auto ch8 = [](f32 v) noexcept -> u8 {
        const f32 cl = (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
        return as<u8>(cl * 255.0f + 0.5f);
    };
    if (bpp == 1u) {
        if (!color_mask[0]) return;
        const u8 r8 = ch8(clear_color[0]);
        for (u32 y = y0; y < y1; ++y) {
            const u64 row_off = as<u64>(y) * as<u64>(pitch);
            if (row_off + as<u64>(x1) > max_bytes) break;
            mem_set(dst.data() + as<usize>(row_off) + x0, r8, x1 - x0);
        }
    } else if (bpp == 2u) {
        const u8 r8 = ch8(clear_color[0]);
        const u8 g8 = ch8(clear_color[1]);
        for (u32 y = y0; y < y1; ++y) {
            const u64 row_off = as<u64>(y) * as<u64>(pitch);
            if (row_off + as<u64>(x1) * 2u > max_bytes) break;
            u8* row = dst.data() + as<usize>(row_off);
            for (u32 x = x0; x < x1; ++x) {
                if (color_mask[0]) row[x * 2u + 0u] = r8;
                if (color_mask[1]) row[x * 2u + 1u] = g8;
            }
        }
    } else if (bpp == 8u) {
        u16 rgba16[4]{
            f32_to_f16_bits(clear_color[0]),
            f32_to_f16_bits(clear_color[1]),
            f32_to_f16_bits(clear_color[2]),
            f32_to_f16_bits(clear_color[3]),
        };
        for (u32 y = y0; y < y1; ++y) {
            const u64 row_off = as<u64>(y) * as<u64>(pitch);
            if (row_off + as<u64>(x1) * 8u > max_bytes) break;
            u16* row = reinterpret_cast<u16*>(dst.data() + as<usize>(row_off));
            for (u32 x = x0; x < x1; ++x) {
                for (u32 c = 0u; c < 4u; ++c) {
                    if (color_mask[c]) row[x * 4u + c] = rgba16[c];
                }
            }
        }
    } else if (bpp == 16u) {
        for (u32 y = y0; y < y1; ++y) {
            const u64 row_off = as<u64>(y) * as<u64>(pitch);
            if (row_off + as<u64>(x1) * 16u > max_bytes) break;
            f32* row = reinterpret_cast<f32*>(dst.data() + as<usize>(row_off));
            for (u32 x = x0; x < x1; ++x) {
                for (u32 c = 0u; c < 4u; ++c) {
                    if (color_mask[c]) row[x * 4u + c] = clear_color[c];
                }
            }
        }
    }
}

/// Appends decimal unsigned integer to `String`.
inline void append_u32_dec(String& s, u32 v) noexcept {
    char buf[16]{};
    usize n = 0u;
    if (v == 0u) {
        s.push_back('0');
        return;
    }
    while (v > 0u && n < sizeof(buf)) {
        buf[n++] = as<char>('0' + (v % 10u));
        v /= 10u;
    }
    while (n > 0u) s.push_back(buf[--n]);
}

/// Expands VS and FS `GpuIrUniformDecl` entries into consecutive `GlesUniformEntry` locations,
/// registering `"name"`, `"name[0]"`, and `"name[i]"` aliases for arrays.
inline void populate_program_uniforms(
    const GpuIrModule& vs_ir,
    const GpuIrModule& fs_ir,
    HashMap<String, i32>& out_locs,
    Array<GlesUniformEntry>& out_map
) noexcept {
    out_locs.clear();
    out_map.clear();

    auto register_stage = [&](const Array<GpuIrUniformDecl>& decls, bool is_vs) noexcept {
        for (const auto& u : decls) {
            const bool is_samp = (u.base == GpuIrBase::Sampler2D);
            const u32 arr_n = (u.array_size > 0u) ? u.array_size : 1u;
            const u32 cols_n = as<u32>((u.cols > 1u) ? u.cols : 1u);
            const u32 elem_cnt = is_samp ? 1u : (arr_n * cols_n);
            if (i32* existing = out_locs.get(u.name.as_ref())) {
                const usize base_idx = as<usize>(*existing - 1);
                for (u32 k = 0u; k < elem_cnt && base_idx + k < out_map.size(); ++k) {
                    if (is_vs) out_map[base_idx + k].vs_slot = as<i32>(u.slot + k);
                    else out_map[base_idx + k].fs_slot = as<i32>(u.slot + k);
                }
                continue;
            }
            const i32 base_loc = as<i32>(out_map.size()) + 1;
            for (u32 k = 0u; k < elem_cnt; ++k) {
                GlesUniformEntry e{};
                e.vs_slot = is_vs ? as<i32>(u.slot + k) : -1;
                e.fs_slot = is_vs ? -1 : as<i32>(u.slot + k);
                e.base = u.base;
                e.is_sampler = is_samp;
                out_map.push_back(e);
            }
            out_locs.put(String::from(u.name.as_ref()), base_loc);
            if (!is_samp && arr_n > 1u) {
                for (u32 i = 0u; i < arr_n; ++i) {
                    String alias = String::from(u.name.as_ref());
                    alias.push_back('[');
                    append_u32_dec(alias, i);
                    alias.push_back(']');
                    out_locs.put(keel::move(alias), base_loc + as<i32>(i * cols_n));
                }
            }
        }
    };

    register_stage(vs_ir.uniforms, true);
    register_stage(fs_ir.uniforms, false);
}

[[nodiscard]] inline i32 lookup_uniform_location(const HashMap<String, i32>& locs, const char* name) noexcept {
    if (!name) return -1;
    const StringRef req(name);
    if (const i32* loc = locs.get(req)) return *loc;
    if (req.ends_with("[0]")) {
        const StringRef base(req.data(), req.size() - 3u);
        if (const i32* loc = locs.get(base)) return *loc;
    }
    return -1;
}

[[nodiscard]] inline u32 tex_bpp_from_fmt(u32 internal_fmt) noexcept {
    if (internal_fmt == kGlR8) return 1u;
    if (internal_fmt == kGlRg8) return 2u;
    if (internal_fmt == kGlR32f) return 4u;
    if (internal_fmt == kGlRgba16f) return 8u;
    if (internal_fmt == kGlRgba32f) return 16u;
    return 4u;
}

/// Reads `[x..x+w) x [y..y+h)` in OpenGL bottom-left coordinates into `dst_pixels` as `GL_RGBA` / `GL_UNSIGNED_BYTE`.
/// When `src_is_bgra` is true (scanout FBO 0), flips Y from top-left surface coordinates and swaps B<->R.
inline void read_pixels_rgba(
    ByteRef src, u32 sw, u32 sh, u32 spitch, u32 sbpp, bool src_is_bgra,
    i32 x, i32 y, i32 w, i32 h, u32 format, u32 type, void* dst_pixels
) noexcept {
    if (src.empty() || !dst_pixels || w <= 0 || h <= 0 || sw == 0u || sh == 0u) return;
    if (format != 0x1908u /* GL_RGBA */ || type != kGlUnsignedByte || sbpp != 4u) return;
    u32* out = static_cast<u32*>(dst_pixels);
    const u64 max_bytes = as<u64>(src.size());
    for (i32 row = 0; row < h; ++row) {
        const i32 gl_y = y + row;
        const i32 surf_y = src_is_bgra ? (as<i32>(sh) - 1 - gl_y) : gl_y;
        u32* out_row = out + as<usize>(row) * as<usize>(w);
        if (surf_y < 0 || surf_y >= as<i32>(sh)) {
            mem_zero(out_row, as<usize>(w) * 4u);
            continue;
        }
        const u64 row_off = as<u64>(surf_y) * as<u64>(spitch);
        if (row_off + as<u64>(sw) * 4u > max_bytes) {
            mem_zero(out_row, as<usize>(w) * 4u);
            continue;
        }
        const u32* src_row = reinterpret_cast<const u32*>(src.data() + as<usize>(row_off));
        for (i32 col = 0; col < w; ++col) {
            const i32 sx = x + col;
            if (sx < 0 || sx >= as<i32>(sw)) {
                out_row[col] = 0u;
                continue;
            }
            const u32 px = src_row[sx];
            if (src_is_bgra) {
                // BGRA8 (B,G,R,A bytes -> 0xAARRGGBB) => RGBA8 (R,G,B,A bytes -> 0xAABBGGRR)
                out_row[col] = (px & 0xFF00FF00u) | ((px & 0x00FF0000u) >> 16u) | ((px & 0x000000FFu) << 16u);
            } else {
                out_row[col] = px;
            }
        }
    }
}

/// Scales/flips/swizzles a color rectangle between two color buffers using OpenGL bottom-left coordinates.
/// Supports `GL_NEAREST` (0x2600) and bilinear `GL_LINEAR` (0x2601), plus `BGRA8 <-> RGBA8` swizzle.
inline void blit_framebuffer_color(
    MutByteRef dst, u32 dw, u32 dh, u32 dpitch, u32 dbpp, bool dst_bgra,
    ByteRef src, u32 sw, u32 sh, u32 spitch, u32 sbpp, bool src_bgra,
    i32 sx0, i32 sy0, i32 sx1, i32 sy1,
    i32 dx0, i32 dy0, i32 dx1, i32 dy1,
    u32 filter
) noexcept {
    if (dst.empty() || src.empty() || sw == 0u || sh == 0u || dw == 0u || dh == 0u) return;
    if (sx0 == sx1 || sy0 == sy1 || dx0 == dx1 || dy0 == dy1) return;
    if (sbpp != dbpp) return;

    auto swap_rb = [](u32 px) noexcept -> u32 {
        return (px & 0xFF00FF00u) | ((px & 0x00FF0000u) >> 16u) | ((px & 0x000000FFu) << 16u);
    };
    auto unpack_ch = [](u32 px, bool bgra, u32 out_rgba[4]) noexcept {
        if (bgra) {
            out_rgba[0] = (px >> 16u) & 0xFFu;
            out_rgba[1] = (px >> 8u) & 0xFFu;
            out_rgba[2] = px & 0xFFu;
            out_rgba[3] = (px >> 24u) & 0xFFu;
        } else {
            out_rgba[0] = px & 0xFFu;
            out_rgba[1] = (px >> 8u) & 0xFFu;
            out_rgba[2] = (px >> 16u) & 0xFFu;
            out_rgba[3] = (px >> 24u) & 0xFFu;
        }
    };
    auto pack_ch = [](const u32 rgba[4], bool bgra) noexcept -> u32 {
        if (bgra) {
            return (rgba[2] & 0xFFu) | ((rgba[1] & 0xFFu) << 8u) | ((rgba[0] & 0xFFu) << 16u) | ((rgba[3] & 0xFFu) << 24u);
        }
        return (rgba[0] & 0xFFu) | ((rgba[1] & 0xFFu) << 8u) | ((rgba[2] & 0xFFu) << 16u) | ((rgba[3] & 0xFFu) << 24u);
    };

    const i32 d_min_x = (dx0 < dx1) ? dx0 : dx1;
    const i32 d_max_x = (dx0 < dx1) ? dx1 : dx0;
    const i32 d_min_y = (dy0 < dy1) ? dy0 : dy1;
    const i32 d_max_y = (dy0 < dy1) ? dy1 : dy0;
    const f32 dst_w_f = as<f32>(dx1 - dx0);
    const f32 dst_h_f = as<f32>(dy1 - dy0);
    const f32 src_w_f = as<f32>(sx1 - sx0);
    const f32 src_h_f = as<f32>(sy1 - sy0);
    const bool do_linear = (filter == 0x2601u /* GL_LINEAR */ && sbpp == 4u);
    const bool need_swizzle = (sbpp == 4u && src_bgra != dst_bgra);
    const u64 src_max = as<u64>(src.size());
    const u64 dst_max = as<u64>(dst.size());

    auto clamp_i = [](i32 v, i32 hi) noexcept -> i32 {
        return (v < 0) ? 0 : ((v >= hi) ? (hi - 1) : v);
    };
    auto load_px4 = [&](i32 surf_x, i32 surf_y) noexcept -> u32 {
        const i32 cx = clamp_i(surf_x, as<i32>(sw));
        const i32 cy = clamp_i(surf_y, as<i32>(sh));
        const u64 off = as<u64>(cy) * as<u64>(spitch) + as<u64>(cx) * 4u;
        if (off + 4u > src_max) return 0u;
        u32 v = 0u;
        mem_copy(&v, src.data() + as<usize>(off), 4u);
        return v;
    };

    for (i32 gy = d_min_y; gy < d_max_y; ++gy) {
        const i32 dst_sy = dst_bgra ? (as<i32>(dh) - 1 - gy) : gy;
        if (dst_sy < 0 || dst_sy >= as<i32>(dh)) continue;
        const u64 dst_row_off = as<u64>(dst_sy) * as<u64>(dpitch);
        if (dst_row_off + as<u64>(dw) * dbpp > dst_max) continue;

        const f32 ty = ((as<f32>(gy) + 0.5f) - as<f32>(dy0)) / dst_h_f;
        const f32 src_gy = as<f32>(sy0) + ty * src_h_f - 0.5f;
        const f32 src_sy_f = src_bgra ? (as<f32>(sh - 1u) - src_gy) : src_gy;

        for (i32 gx = d_min_x; gx < d_max_x; ++gx) {
            if (gx < 0 || gx >= as<i32>(dw)) continue;
            const f32 tx = ((as<f32>(gx) + 0.5f) - as<f32>(dx0)) / dst_w_f;
            const f32 src_sx_f = as<f32>(sx0) + tx * src_w_f - 0.5f;

            if (sbpp == 4u) {
                u32 out_px = 0u;
                if (do_linear) {
                    const i32 ix0 = as<i32>(src_sx_f >= 0.0f ? src_sx_f : (src_sx_f - 1.0f));
                    const i32 iy0 = as<i32>(src_sy_f >= 0.0f ? src_sy_f : (src_sy_f - 1.0f));
                    f32 fx = src_sx_f - as<f32>(ix0);
                    f32 fy = src_sy_f - as<f32>(iy0);
                    if (fx < 0.0f) fx = 0.0f; else if (fx > 1.0f) fx = 1.0f;
                    if (fy < 0.0f) fy = 0.0f; else if (fy > 1.0f) fy = 1.0f;
                    u32 c00[4]{}, c10[4]{}, c01[4]{}, c11[4]{}, res[4]{};
                    unpack_ch(load_px4(ix0, iy0), src_bgra, c00);
                    unpack_ch(load_px4(ix0 + 1, iy0), src_bgra, c10);
                    unpack_ch(load_px4(ix0, iy0 + 1), src_bgra, c01);
                    unpack_ch(load_px4(ix0 + 1, iy0 + 1), src_bgra, c11);
                    const f32 wx0 = 1.0f - fx, wy0 = 1.0f - fy;
                    for (u32 k = 0u; k < 4u; ++k) {
                        const f32 top = as<f32>(c00[k]) * wx0 + as<f32>(c10[k]) * fx;
                        const f32 bot = as<f32>(c01[k]) * wx0 + as<f32>(c11[k]) * fx;
                        res[k] = as<u32>(top * wy0 + bot * fy + 0.5f);
                    }
                    out_px = pack_ch(res, dst_bgra);
                } else {
                    const i32 ix = clamp_i(as<i32>(src_sx_f + 0.5f), as<i32>(sw));
                    const i32 iy = clamp_i(as<i32>(src_sy_f + 0.5f), as<i32>(sh));
                    out_px = load_px4(ix, iy);
                    if (need_swizzle) out_px = swap_rb(out_px);
                }
                mem_copy(dst.data() + as<usize>(dst_row_off + as<u64>(gx) * 4u), &out_px, 4u);
            } else {
                const i32 ix = clamp_i(as<i32>(src_sx_f + 0.5f), as<i32>(sw));
                const i32 iy = clamp_i(as<i32>(src_sy_f + 0.5f), as<i32>(sh));
                const u64 s_off = as<u64>(iy) * as<u64>(spitch) + as<u64>(ix) * sbpp;
                const u64 d_off = dst_row_off + as<u64>(gx) * dbpp;
                if (s_off + sbpp <= src_max && d_off + dbpp <= dst_max) {
                    mem_copy(dst.data() + as<usize>(d_off), src.data() + as<usize>(s_off), sbpp);
                }
            }
        }
    }
}

} // namespace cmdeck::gles3_detail
