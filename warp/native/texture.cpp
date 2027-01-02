// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "warp.h"

#include "apic_internal.h"
#include "error.h"
#include "texture.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
std::unordered_set<uint64_t> g_host_textures;
std::mutex g_host_textures_mutex;
}  // anonymous namespace

// ============================================================================
// CPU Host Texture Implementation
// ============================================================================

using wp::get_texture_bytes_per_channel;
using wp::Texture;

uint64_t wp_texture_create_host(
    int ndim,
    int num_mip_levels,
    int* mip_widths,
    int* mip_heights,
    int* mip_depths,
    int num_channels,
    int dtype,
    int filter_mode,
    int mip_filter_mode,
    int* address_modes,
    bool use_normalized_coords,
    void** mip_data_ptrs_out
)
{
    if (ndim < 1 || ndim > 3) {
        wp::set_error_string("Warp error: Number of texture dimensions must be 1, 2, or 3, got %d", ndim);
        return 0;
    }

    if (num_mip_levels < 1 || num_mip_levels > WP_TEXTURE_MAX_MIP_LEVELS) {
        wp::set_error_string(
            "Warp error: Number of texture mip levels must be in [1, %d], got %d", WP_TEXTURE_MAX_MIP_LEVELS,
            num_mip_levels
        );
        return 0;
    }

    for (int i = 0; i < num_mip_levels; i++) {
        if (mip_widths[i] <= 0) {
            wp::set_error_string(
                "Warp error: Texture width must be a positive integer at mip level %d, got %d", i, mip_widths[i]
            );
            return 0;
        }
        if (ndim > 1 && mip_heights[i] <= 0) {
            wp::set_error_string(
                "Warp error: Texture height must be a positive integer at mip level %d, got %d", i, mip_heights[i]
            );
            return 0;
        }
        if (ndim > 2 && mip_depths[i] <= 0) {
            wp::set_error_string(
                "Warp error: Texture depth must be a positive integer at mip level %d, got %d", i, mip_depths[i]
            );
            return 0;
        }
    }

    if (num_channels != 1 && num_channels != 2 && num_channels != 4) {
        wp::set_error_string("Warp error: Textures support 1, 2, or 4 channels, got (%d)", num_channels);
        return 0;
    }

    int32_t addr_u = address_modes[0];
    int32_t addr_v = ndim > 1 ? address_modes[1] : 0;
    int32_t addr_w = ndim > 2 ? address_modes[2] : 0;

    Texture* tex = new (wp_alloc_host(sizeof(Texture), "(native:texture)")) Texture(
        ndim, num_mip_levels, mip_widths, mip_heights, mip_depths, num_channels, dtype, filter_mode, mip_filter_mode,
        addr_u, addr_v, addr_w, use_normalized_coords
    );

    if (mip_data_ptrs_out) {
        for (int i = 0; i < num_mip_levels; i++) {
            mip_data_ptrs_out[i] = tex->mip_data[i];
        }
    }

    const uint64_t tex_handle = reinterpret_cast<uint64_t>(tex);
    {
        std::lock_guard<std::mutex> lock(g_host_textures_mutex);
        g_host_textures.insert(tex_handle);
    }

    return tex_handle;
}

void wp_texture_destroy_host(uint64_t tex_handle)
{
    if (!tex_handle)
        return;

    {
        std::lock_guard<std::mutex> lock(g_host_textures_mutex);
        g_host_textures.erase(tex_handle);
    }

    Texture* tex = (Texture*)tex_handle;
    tex->~Texture();
    wp_free_host(tex);
}

namespace wp {

bool texture_is_live_host(uint64_t tex_handle)
{
    if (!tex_handle)
        return false;
    std::lock_guard<std::mutex> lock(g_host_textures_mutex);
    return g_host_textures.find(tex_handle) != g_host_textures.end();
}

bool texture_snapshot_host(uint64_t tex_handle, APICTextureRecord& rec_out, std::vector<uint8_t>& data_out)
{
    if (!tex_handle)
        return false;

    std::lock_guard<std::mutex> lock(g_host_textures_mutex);
    if (g_host_textures.find(tex_handle) == g_host_textures.end())
        return false;

    const Texture* tex = reinterpret_cast<const Texture*>(tex_handle);
    const int ndim = (tex->depth > 0) ? 3 : ((tex->height > 0) ? 2 : 1);
    const int bytes_per_channel = get_texture_bytes_per_channel(tex->dtype);
    if (bytes_per_channel <= 0 || tex->num_mip_levels < 1 || tex->num_mip_levels > WP_TEXTURE_MAX_MIP_LEVELS)
        return false;

    uint64_t total_bytes = 0;
    for (int level = 0; level < tex->num_mip_levels; ++level) {
        const uint64_t level_bytes = static_cast<uint64_t>(tex->mip_widths_arr[level])
            * static_cast<uint64_t>(tex->mip_heights_arr[level]) * static_cast<uint64_t>(tex->mip_depths_arr[level])
            * static_cast<uint64_t>(tex->num_channels) * static_cast<uint64_t>(bytes_per_channel);
        total_bytes += level_bytes;
    }

    rec_out = {};
    rec_out.original_handle = tex_handle;
    rec_out.data_size = total_bytes;
    rec_out.width = tex->width;
    rec_out.height = tex->height;
    rec_out.depth = tex->depth;
    rec_out.ndim = static_cast<uint8_t>(ndim);
    rec_out.num_channels = static_cast<uint8_t>(tex->num_channels);
    rec_out.dtype = static_cast<uint8_t>(tex->dtype);
    rec_out.filter_mode = static_cast<uint8_t>(tex->filter_mode);
    rec_out.mip_filter_mode = static_cast<uint8_t>(tex->mip_filter_mode);
    rec_out.num_mip_levels = static_cast<uint8_t>(tex->num_mip_levels);
    rec_out.address_mode_u = static_cast<uint8_t>(tex->address_mode_u);
    rec_out.address_mode_v = static_cast<uint8_t>(tex->address_mode_v);
    rec_out.address_mode_w = static_cast<uint8_t>(tex->address_mode_w);
    rec_out.use_normalized_coords = tex->use_normalized_coords ? 1 : 0;
    rec_out.surface_access = 0;

    data_out.resize(static_cast<size_t>(total_bytes));
    if (total_bytes > 0)
        memcpy(data_out.data(), tex->data, static_cast<size_t>(total_bytes));

    return true;
}

}  // namespace wp

#if WP_ENABLE_CUDA

// ============================================================================
// CUDA Device Texture Implementation
// ============================================================================

#include "cuda_util.h"

namespace {
struct DeviceTextureInfo {
    void* context = nullptr;
    uint64_t array_handle = 0;
    APICTextureRecord record = {};
};

struct PinnedDeviceArray {
    uint32_t active_snapshots = 0;
    bool destroy_pending = false;
    bool is_mipmapped = false;
};

std::map<std::pair<void*, uint64_t>, DeviceTextureInfo> g_device_textures;
std::map<std::pair<void*, uint64_t>, PinnedDeviceArray> g_pinned_device_arrays;
std::mutex g_device_textures_mutex;

void* resolve_texture_cuda_context(void* context)
{
    if (context)
        return context;
    CUcontext current = nullptr;
    if (check_cu(cuCtxGetCurrent_f(&current)))
        return static_cast<void*>(current);
    return nullptr;
}

bool cuda_format_to_texture_dtype(CUarray_format format, int32_t& dtype_out)
{
    switch (format) {
    case CU_AD_FORMAT_UNSIGNED_INT8:
        dtype_out = WP_TEXTURE_DTYPE_UINT8;
        return true;
    case CU_AD_FORMAT_UNSIGNED_INT16:
        dtype_out = WP_TEXTURE_DTYPE_UINT16;
        return true;
    case CU_AD_FORMAT_UNSIGNED_INT32:
        dtype_out = WP_TEXTURE_DTYPE_UINT32;
        return true;
    case CU_AD_FORMAT_SIGNED_INT8:
        dtype_out = WP_TEXTURE_DTYPE_INT8;
        return true;
    case CU_AD_FORMAT_SIGNED_INT16:
        dtype_out = WP_TEXTURE_DTYPE_INT16;
        return true;
    case CU_AD_FORMAT_SIGNED_INT32:
        dtype_out = WP_TEXTURE_DTYPE_INT32;
        return true;
    case CU_AD_FORMAT_HALF:
        dtype_out = WP_TEXTURE_DTYPE_FLOAT16;
        return true;
    case CU_AD_FORMAT_FLOAT:
        dtype_out = WP_TEXTURE_DTYPE_FLOAT32;
        return true;
    default:
        return false;
    }
}
}  // anonymous namespace

// Helper function to get CUDA array format from dtype
static CUarray_format get_cuda_format(int dtype)
{
    switch (dtype) {
    case WP_TEXTURE_DTYPE_UINT8:
        return CU_AD_FORMAT_UNSIGNED_INT8;
    case WP_TEXTURE_DTYPE_UINT16:
        return CU_AD_FORMAT_UNSIGNED_INT16;
    case WP_TEXTURE_DTYPE_UINT32:
        return CU_AD_FORMAT_UNSIGNED_INT32;
    case WP_TEXTURE_DTYPE_INT8:
        return CU_AD_FORMAT_SIGNED_INT8;
    case WP_TEXTURE_DTYPE_INT16:
        return CU_AD_FORMAT_SIGNED_INT16;
    case WP_TEXTURE_DTYPE_INT32:
        return CU_AD_FORMAT_SIGNED_INT32;
    case WP_TEXTURE_DTYPE_FLOAT16:
        return CU_AD_FORMAT_HALF;
    case WP_TEXTURE_DTYPE_FLOAT32:
    default:
        return CU_AD_FORMAT_FLOAT;
    }
}

// Helper function to convert address mode int to CUDA address mode
static CUaddress_mode get_cuda_address_mode(int address_mode)
{
    switch (address_mode) {
    case 0:
        return CU_TR_ADDRESS_MODE_WRAP;
    case 1:
        return CU_TR_ADDRESS_MODE_CLAMP;
    case 2:
        return CU_TR_ADDRESS_MODE_MIRROR;
    case 3:
        return CU_TR_ADDRESS_MODE_BORDER;
    default:
        return CU_TR_ADDRESS_MODE_CLAMP;
    }
}

uint64_t wp_texture_create_device(
    void* context, int ndim, int* shape, int num_channels, int dtype, bool surface_access, int num_mip_levels
)
{
    if (ndim < 1 || ndim > 3) {
        wp::set_error_string("Warp error: Number of texture dimensions must be 1, 2, or 3, got %d", ndim);
        return 0;
    }

    for (int i = 0; i < ndim; i++) {
        if (shape[i] <= 0) {
            wp::set_error_string(
                "Warp error: Texture dimensions must be positive integers, got %d at dimension %d", shape[i], i
            );
            return 0;
        }
    }

    if (num_channels != 1 && num_channels != 2 && num_channels != 4) {
        wp::set_error_string("Warp error: Textures support 1, 2, or 4 channels, got (%d)", num_channels);
        return 0;
    }

    if (num_mip_levels < 1 || num_mip_levels > WP_TEXTURE_MAX_MIP_LEVELS) {
        wp::set_error_string(
            "Warp error: Number of texture mip levels must be in [1, %d], got %d", WP_TEXTURE_MAX_MIP_LEVELS,
            num_mip_levels
        );
        return 0;
    }

    ContextGuard guard(context);

    size_t width = shape[0];
    size_t height = ndim > 1 ? shape[1] : 0;
    size_t depth = ndim > 2 ? shape[2] : 0;

    CUarray_format format = get_cuda_format(dtype);

    CUDA_ARRAY3D_DESCRIPTOR arr_desc = {};
    arr_desc.Width = width;
    arr_desc.Height = height;
    arr_desc.Depth = depth;
    arr_desc.Format = format;
    arr_desc.NumChannels = num_channels;
    arr_desc.Flags = surface_access ? CUDA_ARRAY3D_SURFACE_LDST : 0;

    if (num_mip_levels > 1) {
        CUmipmappedArray mipmap_array = NULL;
        if (!check_cu(cuMipmappedArrayCreate_f(&mipmap_array, &arr_desc, (unsigned int)num_mip_levels))) {
            return 0;
        }
        return reinterpret_cast<uint64_t>(mipmap_array);
    }

    CUarray cuda_array = NULL;
    if (!check_cu(cuArray3DCreate_f(&cuda_array, &arr_desc))) {
        return 0;
    }
    return reinterpret_cast<uint64_t>(cuda_array);
}

void wp_texture_destroy_device(void* context, uint64_t array_handle, bool is_mipmapped)
{
    if (array_handle != 0) {
        void* resolved_context = resolve_texture_cuda_context(context);
        std::lock_guard<std::mutex> lock(g_device_textures_mutex);
        for (auto it = g_device_textures.begin(); it != g_device_textures.end();) {
            if (it->first.first == resolved_context && it->second.array_handle == array_handle)
                it = g_device_textures.erase(it);
            else
                ++it;
        }
        auto pin_it = g_pinned_device_arrays.find({ resolved_context, array_handle });
        if (pin_it != g_pinned_device_arrays.end() && pin_it->second.active_snapshots > 0) {
            pin_it->second.destroy_pending = true;
            pin_it->second.is_mipmapped = is_mipmapped;
            return;
        }
    }
    release_or_defer(is_mipmapped ? ReleaseKind::MipmappedArray : ReleaseKind::Array, context, array_handle);
}

uint64_t wp_texture_get_mip_level_array_device(void* context, uint64_t mipmap_array_handle, int level)
{
    if (!mipmap_array_handle) {
        wp::set_error_string("Warp error: Null mipmapped array handle");
        return 0;
    }

    ContextGuard guard(context);

    CUarray level_array = NULL;
    if (!check_cu(
            cuMipmappedArrayGetLevel_f(&level_array, (CUmipmappedArray)mipmap_array_handle, (unsigned int)level)
        )) {
        return 0;
    }
    return reinterpret_cast<uint64_t>(level_array);
}

bool wp_texture_copy_device(
    void* context,
    unsigned width_bytes,
    unsigned height,
    unsigned depth,
    int dst_memory_type,
    uint64_t dst_handle,
    unsigned dst_pitch,
    unsigned dst_height,
    int src_memory_type,
    uint64_t src_handle,
    unsigned src_pitch,
    unsigned src_height,
    void* stream
)
{
    ContextGuard guard(context);

    CUstream cuda_stream = static_cast<CUstream>(stream);

    CUDA_MEMCPY3D copy_params = {};
    copy_params.WidthInBytes = width_bytes;
    copy_params.Height = height;
    copy_params.Depth = depth;

    copy_params.dstMemoryType = static_cast<CUmemorytype>(dst_memory_type);
    if (dst_memory_type == CU_MEMORYTYPE_HOST) {
        copy_params.dstHost = reinterpret_cast<void*>(dst_handle);
    } else if (dst_memory_type == CU_MEMORYTYPE_DEVICE) {
        copy_params.dstDevice = static_cast<CUdeviceptr>(dst_handle);
    } else if (dst_memory_type == CU_MEMORYTYPE_ARRAY) {
        copy_params.dstArray = reinterpret_cast<CUarray>(dst_handle);
    } else {
        wp::set_error_string("Invalid destination memory type %d", dst_memory_type);
        return false;
    }
    copy_params.dstPitch = dst_pitch;
    copy_params.dstHeight = dst_height;

    copy_params.srcMemoryType = static_cast<CUmemorytype>(src_memory_type);
    if (src_memory_type == CU_MEMORYTYPE_HOST) {
        copy_params.srcHost = reinterpret_cast<void*>(src_handle);
    } else if (src_memory_type == CU_MEMORYTYPE_DEVICE) {
        copy_params.srcDevice = static_cast<CUdeviceptr>(src_handle);
    } else if (src_memory_type == CU_MEMORYTYPE_ARRAY) {
        copy_params.srcArray = reinterpret_cast<CUarray>(src_handle);
    } else {
        wp::set_error_string("Invalid source memory type %d", src_memory_type);
        return false;
    }
    copy_params.srcPitch = src_pitch;
    copy_params.srcHeight = src_height;

    return check_cu(cuMemcpy3DAsync_f(&copy_params, cuda_stream));
}

bool wp_texture_descriptor_from_cuda_array(void* context, uint64_t array_handle, wp::cuda_array_desc_t* desc_out)
{
    if (!array_handle || !desc_out) {
        wp::set_error_string("Warp error: NULL array handle");
        return false;
    }

    ContextGuard guard(context);

    CUarray cuda_array = reinterpret_cast<CUarray>(array_handle);

    CUDA_ARRAY3D_DESCRIPTOR desc;
    if (!check_cu(cuArray3DGetDescriptor_f(&desc, cuda_array)))
        return false;

    if (!cuda_format_to_texture_dtype(desc.Format, desc_out->dtype)) {
        wp::set_error_string("Warp error: Unsupported texture format");
        return false;
    }

    desc_out->shape[0] = int32_t(desc.Width);
    desc_out->shape[1] = int32_t(desc.Height);
    desc_out->shape[2] = int32_t(desc.Depth);

    if (desc.Depth == 0) {
        if (desc.Height == 0)
            desc_out->ndim = 1;
        else
            desc_out->ndim = 2;
    } else {
        desc_out->ndim = 3;
    }

    // TODO: desc.Flags?

    desc_out->num_channels = int32_t(desc.NumChannels);

    return true;
}

uint64_t wp_texture_object_create_device(
    void* context,
    uint64_t array_handle,
    int ndim,
    int filter_mode,
    int mip_filter_mode,
    int* address_modes,
    bool use_normalized_coords,
    int num_mip_levels
)
{
    if (!array_handle) {
        wp::set_error_string("Null texture array handle");
        return 0;
    }

    if (ndim < 1 || ndim > 3) {
        wp::set_error_string("Number of texture dimensions must be 1, 2, or 3, got %d", ndim);
        return 0;
    }

    if (num_mip_levels < 1 || num_mip_levels > WP_TEXTURE_MAX_MIP_LEVELS) {
        wp::set_error_string(
            "Number of texture mip levels must be in [1, %d], got %d", WP_TEXTURE_MAX_MIP_LEVELS, num_mip_levels
        );
        return 0;
    }

    ContextGuard guard(context);

    CUDA_RESOURCE_DESC res_desc = {};
    if (num_mip_levels > 1) {
        res_desc.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
        res_desc.res.mipmap.hMipmappedArray = reinterpret_cast<CUmipmappedArray>(array_handle);
    } else {
        res_desc.resType = CU_RESOURCE_TYPE_ARRAY;
        res_desc.res.array.hArray = reinterpret_cast<CUarray>(array_handle);
    }
    res_desc.flags = 0;

    CUDA_TEXTURE_DESC tex_desc = {};

    for (int i = 0; i < 3; i++) {
        if (i < ndim)
            tex_desc.addressMode[i] = get_cuda_address_mode(address_modes[i]);
        else
            tex_desc.addressMode[i] = CU_TR_ADDRESS_MODE_CLAMP;
    }

    tex_desc.filterMode = (filter_mode == 0) ? CU_TR_FILTER_MODE_POINT : CU_TR_FILTER_MODE_LINEAR;

    // Coordinate mode: normalized [0,1] or texel space [0,width/height]
    // For uint8/uint16 textures, CUDA automatically normalizes values to [0,1] when sampled
    // (since CU_TRSF_READ_AS_INTEGER is NOT set). Float32 textures return values as-is.
    tex_desc.flags = use_normalized_coords ? CU_TRSF_NORMALIZED_COORDINATES : 0;

    tex_desc.maxAnisotropy = 0;
    tex_desc.mipmapFilterMode = (mip_filter_mode == 0) ? CU_TR_FILTER_MODE_POINT : CU_TR_FILTER_MODE_LINEAR;
    tex_desc.mipmapLevelBias = 0;
    tex_desc.minMipmapLevelClamp = 0;
    tex_desc.maxMipmapLevelClamp = (num_mip_levels > 1) ? (float)(num_mip_levels - 1) : 0.0f;

    CUtexObject tex_object = 0;
    if (!check_cu(cuTexObjectCreate_f(&tex_object, &res_desc, &tex_desc, nullptr)))
        return 0;

    if (tex_object != 0) {
        CUarray base_array = nullptr;
        bool have_base = false;
        if (num_mip_levels > 1) {
            have_base = check_cu(
                cuMipmappedArrayGetLevel_f(&base_array, reinterpret_cast<CUmipmappedArray>(array_handle), 0)
            );
        } else {
            base_array = reinterpret_cast<CUarray>(array_handle);
            have_base = true;
        }
        CUDA_ARRAY3D_DESCRIPTOR arr_desc = {};
        int32_t dtype_code = 0;
        if (have_base && base_array && check_cu(cuArray3DGetDescriptor_f(&arr_desc, base_array))
            && cuda_format_to_texture_dtype(arr_desc.Format, dtype_code)) {
            void* resolved_context = resolve_texture_cuda_context(context);
            DeviceTextureInfo info = {};
            info.context = resolved_context;
            info.array_handle = array_handle;
            info.record.original_handle = tex_object;
            info.record.width = static_cast<int32_t>(arr_desc.Width);
            info.record.height = ndim > 1 ? static_cast<int32_t>(arr_desc.Height) : 0;
            info.record.depth = ndim > 2 ? static_cast<int32_t>(arr_desc.Depth) : 0;
            info.record.ndim = static_cast<uint8_t>(ndim);
            info.record.num_channels = static_cast<uint8_t>(arr_desc.NumChannels);
            info.record.dtype = static_cast<uint8_t>(dtype_code);
            info.record.filter_mode = static_cast<uint8_t>(filter_mode);
            info.record.mip_filter_mode = static_cast<uint8_t>(mip_filter_mode);
            info.record.num_mip_levels = static_cast<uint8_t>(num_mip_levels);
            info.record.address_mode_u = static_cast<uint8_t>(address_modes[0]);
            info.record.address_mode_v = static_cast<uint8_t>(ndim > 1 ? address_modes[1] : WP_TEXTURE_ADDRESS_CLAMP);
            info.record.address_mode_w = static_cast<uint8_t>(ndim > 2 ? address_modes[2] : WP_TEXTURE_ADDRESS_CLAMP);
            info.record.use_normalized_coords = use_normalized_coords ? 1 : 0;
            info.record.surface_access = (arr_desc.Flags & CUDA_ARRAY3D_SURFACE_LDST) != 0 ? 1 : 0;

            std::lock_guard<std::mutex> lock(g_device_textures_mutex);
            g_device_textures[{ resolved_context, tex_object }] = info;
        }
    }

    return tex_object;
}

void wp_texture_object_destroy_device(void* context, uint64_t tex_handle)
{
    if (tex_handle != 0) {
        void* resolved_context = resolve_texture_cuda_context(context);
        std::lock_guard<std::mutex> lock(g_device_textures_mutex);
        g_device_textures.erase({ resolved_context, tex_handle });
    }
    release_or_defer(ReleaseKind::TextureObject, context, tex_handle);
}

namespace wp {

bool texture_is_live_device(void* context, uint64_t tex_handle)
{
    if (!tex_handle)
        return false;
    void* resolved_context = resolve_texture_cuda_context(context);
    std::lock_guard<std::mutex> lock(g_device_textures_mutex);
    return g_device_textures.find({ resolved_context, tex_handle }) != g_device_textures.end();
}

bool texture_snapshot_device(
    void* context, uint64_t tex_handle, APICTextureRecord& rec_out, std::vector<uint8_t>& data_out
)
{
    if (!tex_handle)
        return false;

    void* resolved_context = resolve_texture_cuda_context(context);
    DeviceTextureInfo info = {};
    {
        std::lock_guard<std::mutex> lock(g_device_textures_mutex);
        auto it = g_device_textures.find({ resolved_context, tex_handle });
        if (it == g_device_textures.end()) {
            wp::set_error_string(
                "Warp APIC error: invalid, expired, or wrong-device CUDA texture handle 0x%llx",
                static_cast<unsigned long long>(tex_handle)
            );
            return false;
        }
        info = it->second;
        g_pinned_device_arrays[{ resolved_context, info.array_handle }].active_snapshots++;
    }

    // Keep the backing CUDA array alive until all mip-level copies complete,
    // without holding g_device_textures_mutex across CUDA API calls.
    struct DeviceArrayPinGuard {
        void* ctx;
        uint64_t arr_handle;
        ~DeviceArrayPinGuard()
        {
            bool should_destroy = false;
            bool mipmapped = false;
            {
                std::lock_guard<std::mutex> lock(g_device_textures_mutex);
                auto it = g_pinned_device_arrays.find({ ctx, arr_handle });
                if (it != g_pinned_device_arrays.end()) {
                    if (it->second.active_snapshots > 0)
                        it->second.active_snapshots--;
                    if (it->second.active_snapshots == 0) {
                        should_destroy = it->second.destroy_pending;
                        mipmapped = it->second.is_mipmapped;
                        g_pinned_device_arrays.erase(it);
                    }
                }
            }
            if (should_destroy) {
                release_or_defer(mipmapped ? ReleaseKind::MipmappedArray : ReleaseKind::Array, ctx, arr_handle);
            }
        }
    } pin_guard { resolved_context, info.array_handle };

    int32_t mip_widths[APIC_TEXTURE_MAX_MIP_LEVELS] = {};
    int32_t mip_heights[APIC_TEXTURE_MAX_MIP_LEVELS] = {};
    int32_t mip_depths[APIC_TEXTURE_MAX_MIP_LEVELS] = {};
    uint64_t total_bytes = 0;
    if (!apic_compute_texture_data_size(info.record, mip_widths, mip_heights, mip_depths, total_bytes))
        return false;
    info.record.data_size = total_bytes;

    ContextGuard guard(resolved_context);
    if (!wp_cuda_context_synchronize(resolved_context)) {
        wp::set_error_string("Warp APIC error: failed to synchronize CUDA context before snapshotting texture");
        return false;
    }

    std::vector<uint8_t> buf(static_cast<size_t>(total_bytes));
    const int bytes_per_channel = wp::get_texture_bytes_per_channel(info.record.dtype);
    size_t offset = 0;
    for (int level = 0; level < info.record.num_mip_levels; ++level) {
        CUarray level_array = nullptr;
        if (info.record.num_mip_levels > 1) {
            if (!check_cu(cuMipmappedArrayGetLevel_f(
                    &level_array, reinterpret_cast<CUmipmappedArray>(info.array_handle), static_cast<unsigned>(level)
                ))) {
                wp::set_error_string("Warp APIC error: failed to query CUDA mipmap level %d for texture", level);
                return false;
            }
        } else {
            level_array = reinterpret_cast<CUarray>(info.array_handle);
        }

        const size_t width_bytes
            = static_cast<size_t>(mip_widths[level]) * info.record.num_channels * bytes_per_channel;
        const size_t level_bytes
            = width_bytes * static_cast<size_t>(mip_heights[level]) * static_cast<size_t>(mip_depths[level]);

        CUDA_MEMCPY3D copy_params = {};
        copy_params.WidthInBytes = width_bytes;
        copy_params.Height = static_cast<size_t>(mip_heights[level]);
        copy_params.Depth = static_cast<size_t>(mip_depths[level]);
        copy_params.srcMemoryType = CU_MEMORYTYPE_ARRAY;
        copy_params.srcArray = level_array;
        copy_params.dstMemoryType = CU_MEMORYTYPE_HOST;
        copy_params.dstHost = buf.data() + offset;
        copy_params.dstPitch = width_bytes;
        copy_params.dstHeight = static_cast<size_t>(mip_heights[level]);

        if (!check_cu(cuMemcpy3D_f(&copy_params))) {
            wp::set_error_string(
                "Warp APIC error: device-to-host copy failed for texture handle 0x%llx mip level %d",
                static_cast<unsigned long long>(tex_handle), level
            );
            return false;
        }
        offset += level_bytes;
    }

    rec_out = info.record;
    data_out = std::move(buf);
    return true;
}

}  // namespace wp

uint64_t wp_surface_object_create_device(void* context, uint64_t array_handle)
{
    ContextGuard guard(context);

    cudaResourceDesc desc = {};
    desc.resType = cudaResourceTypeArray;
    desc.res.array.array = reinterpret_cast<cudaArray_t>(array_handle);

    cudaSurfaceObject_t surface = 0;
    check_cuda(cudaCreateSurfaceObject(&surface, &desc));

    return static_cast<uint64_t>(surface);
}

void wp_surface_object_destroy_device(void* context, uint64_t surface_handle)
{
    release_or_defer(ReleaseKind::SurfaceObject, context, surface_handle);
}

#else  // WP_ENABLE_CUDA

// Stub implementations for non-CUDA builds

uint64_t wp_texture_create_device(
    void* context, int ndim, int* shape, int num_channels, int dtype, bool surface_access, int num_mip_levels
)
{
    wp::set_error_string("Warp error: CUDA not enabled");
    return 0;
}

void wp_texture_destroy_device(void* context, uint64_t array_handle, bool is_mipmapped) { }

uint64_t wp_texture_get_mip_level_array_device(void* context, uint64_t mipmap_array_handle, int level)
{
    wp::set_error_string("Warp error: CUDA not enabled");
    return 0;
}

bool wp_texture_copy_device(
    void* context,
    unsigned width_bytes,
    unsigned height,
    unsigned depth,
    int dst_memory_type,
    uint64_t dst_handle,
    unsigned dst_pitch,
    unsigned dst_height,
    int src_memory_type,
    uint64_t src_handle,
    unsigned src_pitch,
    unsigned src_height,
    void* stream
)
{
    wp::set_error_string("Warp error: CUDA not enabled");
    return false;
}

bool wp_texture_descriptor_from_cuda_array(void* context, uint64_t array_handle, wp::cuda_array_desc_t* desc_out)
{
    wp::set_error_string("Warp error: CUDA not enabled");
    return false;
}

uint64_t wp_texture_object_create_device(
    void* context,
    uint64_t array_handle,
    int ndim,
    int filter_mode,
    int mip_filter_mode,
    int* address_modes,
    bool use_normalized_coords,
    int num_mip_levels
)
{
    wp::set_error_string("Warp error: CUDA not enabled");
    return 0;
}

void wp_texture_object_destroy_device(void* context, uint64_t tex_handle) { }

WP_API uint64_t wp_surface_object_create_device(void* context, uint64_t array_handle)
{
    wp::set_error_string("Warp error: CUDA not enabled");
    return 0;
}

WP_API void wp_surface_object_destroy_device(void* context, uint64_t surface_handle) { }

#endif  // WP_ENABLE_CUDA
