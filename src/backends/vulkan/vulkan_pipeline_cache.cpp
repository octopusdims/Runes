#include "vulkan_pipeline_cache.hpp"
#include <runes/runtime/diagnostics.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <span>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace runes::vulkan::detail {
namespace {
#ifdef VK_KHR_pipeline_binary
namespace fs = std::filesystem;
using Bytes = std::vector<std::uint8_t>;
using Key = VkPipelineBinaryKeyKHR;
constexpr std::size_t max_blobs = 32;
constexpr std::size_t max_entry = 32u << 20;
constexpr std::size_t cache_budget = 256u << 20;

bool valid(const Key &k) { return k.keySize && k.keySize <= sizeof(k.key); }

std::string hex(const Key &k) {
    constexpr char digits[] = "0123456789abcdef";
    std::string out;
    for (unsigned i = 0; i < k.keySize; ++i) {
        out += digits[k.key[i] >> 4];
        out += digits[k.key[i] & 15];
    }
    return out;
}

// The driver supplies both identities, including specialization and layout.
// Never reuse captured data across incompatible devices or driver versions.
fs::path entry_path(NativeDevice &n, VkComputePipelineCreateInfo &create) {
    Key global{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR}, local{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    VkPipelineCreateInfoKHR desc{VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR};
    desc.pNext = &create;
    if (n.vk.vkGetPipelineKeyKHR(n.device, nullptr, &global) != VK_SUCCESS || !valid(global) ||
        n.vk.vkGetPipelineKeyKHR(n.device, &desc, &local) != VK_SUCCESS || !valid(local))
        return {};
    return n.pipeline_cache_directory / ("v1-" + hex(global) + "-" + hex(local) + ".rnvk");
}

// Only accept data from the application's private cache. The checksum catches
// accidental corruption and files moved to a different key, not malicious input.
std::uint64_t checksum(const fs::path &path, std::span<const std::uint8_t> bytes) {
    std::uint64_t h = 14695981039346656037ull;
    for (auto c : path.filename().string()) h = (h ^ std::uint8_t(c)) * 1099511628211ull;
    for (auto b : bytes) h = (h ^ b) * 1099511628211ull;
    return h;
}

struct Binaries {
    NativeDevice &n;
    std::array<VkPipelineBinaryKHR, max_blobs> handles{};
    VkPipelineBinaryHandlesInfoKHR out{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};

    ~Binaries() {
        // A failed vkCreatePipelineBinariesKHR can return partial results.
        for (auto h : handles)
            if (h) n.vk.vkDestroyPipelineBinaryKHR(n.device, h, nullptr);
    }

    bool get(VkPipelineBinaryCreateInfoKHR &info, std::uint32_t count) {
        if (!count || count > max_blobs) return false;
        out.pipelineBinaryCount = count;
        out.pPipelineBinaries = handles.data();
        return n.vk.vkCreatePipelineBinariesKHR(n.device, &info, nullptr, &out) == VK_SUCCESS &&
               out.pipelineBinaryCount == count;
    }

    bool load(const fs::path &path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto size = static_cast<std::streamoff>(file.tellg());
        if (size <= 8 || size > static_cast<std::streamoff>(max_entry)) return false;
        file.seekg(0);
        std::uint64_t expected{};
        Bytes bytes(static_cast<std::size_t>(size) - sizeof(expected));
        if (!file.read(reinterpret_cast<char *>(&expected), sizeof(expected)) ||
            !file.read(reinterpret_cast<char *>(bytes.data()), bytes.size()) || checksum(path, bytes) != expected)
            return false;
        std::span<std::uint8_t> rest{bytes};
        const auto read = [&](std::uint32_t &v) {
            if (rest.size() < sizeof(v)) return false;
            std::memcpy(&v, rest.data(), sizeof(v));
            rest = rest.subspan(sizeof(v));
            return true;
        };
        std::uint32_t count{};
        if (!read(count) || !count || count > max_blobs) return false;
        std::array<Key, max_blobs> keys{};
        std::array<VkPipelineBinaryDataKHR, max_blobs> data{};
        for (unsigned i = 0; i < count; ++i) {
            auto &k = keys[i];
            k.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
            std::uint32_t length{};
            if (!read(k.keySize) || !valid(k) || !read(length) || !length || rest.size() < k.keySize + std::size_t(length))
                return false;
            std::memcpy(k.key, rest.data(), k.keySize);
            data[i] = {length, rest.data() + k.keySize};
            rest = rest.subspan(k.keySize + length);
        }
        if (!rest.empty()) return false;
        VkPipelineBinaryKeysAndDataKHR blobs{count, keys.data(), data.data()};
        VkPipelineBinaryCreateInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
        info.pKeysAndDataInfo = &blobs;
        return get(info, count);
    }

    Bytes capture(VkPipeline pipeline) {
        VkPipelineBinaryCreateInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
        info.pipeline = pipeline;
        if (n.vk.vkCreatePipelineBinariesKHR(n.device, &info, nullptr, &out) != VK_SUCCESS ||
            !get(info, out.pipelineBinaryCount))
            return {};
        Bytes bytes;
        const auto append = [&](std::uint32_t v) {
            const auto *p = reinterpret_cast<const std::uint8_t *>(&v);
            bytes.insert(bytes.end(), p, p + sizeof(v));
        };
        append(out.pipelineBinaryCount);
        for (unsigned i = 0; i < out.pipelineBinaryCount; ++i) {
            VkPipelineBinaryDataInfoKHR query{VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR};
            query.pipelineBinary = handles[i];
            Key key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
            std::size_t size{};
            if (n.vk.vkGetPipelineBinaryDataKHR(n.device, &query, &key, &size, nullptr) != VK_SUCCESS ||
                !valid(key) || !size || size > max_entry || bytes.size() + 16 + key.keySize + size > max_entry)
                return {};
            append(key.keySize);
            append(static_cast<std::uint32_t>(size));
            bytes.insert(bytes.end(), key.key, key.key + key.keySize);
            const auto pos = bytes.size();
            bytes.resize(pos + size);
            if (n.vk.vkGetPipelineBinaryDataKHR(n.device, &query, &key, &size, bytes.data() + pos) != VK_SUCCESS ||
                size != bytes.size() - pos)
                return {};
        }
        return bytes;
    }
};

void store(const fs::path &path, const Bytes &bytes) {
    if (bytes.empty()) return;
    fs::create_directories(path.parent_path());
    std::uintmax_t used = bytes.size() + sizeof(std::uint64_t);
    for (const auto &entry : fs::directory_iterator(path.parent_path())) {
        if (entry.path().extension() != ".rnvk" || entry.path() == path || !entry.is_regular_file()) continue;
        used += entry.file_size();
        if (used > cache_budget) return;
    }
    static std::atomic_uint64_t seq{};
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    const auto tmp = path.parent_path() / ("runes-" + std::to_string(pid) + "-" + std::to_string(seq++) + ".tmp");
    const auto sum = checksum(path, bytes);
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return;
    out.write(reinterpret_cast<const char *>(&sum), sizeof(sum));
    out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    out.close();
    std::error_code ec;
    if (out) fs::rename(tmp, path, ec);
    if (!out || ec) fs::remove(tmp, ec);
}
#endif
} // namespace

VkResult create_compute_pipeline(NativeDevice &n, VkComputePipelineCreateInfo create, VkPipeline &pipeline,
                                 CompilationDiagnostics *diagnostics) {
    const auto compile = [&](const void *chain) {
        auto desc = create;
        desc.pNext = chain;
        const auto start = std::chrono::steady_clock::now();
        const auto status = n.vk.vkCreateComputePipelines(n.device, VK_NULL_HANDLE, 1, &desc, nullptr, &pipeline);
        if (diagnostics)
            diagnostics->native_pipeline_creation_ms = diagnostics->native_pipeline_creation_ms.value_or(0.) +
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return status;
    };
#ifdef VK_KHR_pipeline_binary
    if (!n.pipeline_cache_directory.empty() && n.vk.vkGetPipelineKeyKHR && n.vk.vkCreatePipelineBinariesKHR &&
        n.vk.vkGetPipelineBinaryDataKHR && n.vk.vkDestroyPipelineBinaryKHR && n.vk.vkReleaseCapturedPipelineDataKHR) {
        fs::path file;
        try {
            file = entry_path(n, create);
            if (file.empty()) return compile(create.pNext);
            if (diagnostics) diagnostics->pipeline_binary_cache_hit = false;
            Binaries cached{n};
            if (cached.load(file)) {
                VkPipelineBinaryInfoKHR binaries{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR};
                binaries.pNext = create.pNext;
                binaries.binaryCount = cached.out.pipelineBinaryCount;
                binaries.pPipelineBinaries = cached.handles.data();
                const auto status = compile(&binaries);
                if (status == VK_SUCCESS) {
                    if (diagnostics) diagnostics->pipeline_binary_cache_hit = true;
                    return status;
                }
                if (status == VK_ERROR_DEVICE_LOST) return status;
            }
        } catch (const std::exception &) {
            return compile(create.pNext);
        }
        VkPipelineCreateFlags2CreateInfoKHR capture{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR};
        capture.flags = create.flags | VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;
        capture.pNext = create.pNext;
        const auto result = compile(&capture);
        if (result == VK_ERROR_DEVICE_LOST) return result;
        if (result != VK_SUCCESS) return compile(create.pNext);
        try {
            store(file, Binaries{n}.capture(pipeline));
        } catch (const std::exception &) {
            // Storage is best effort; the pipeline itself is already usable.
        }
        VkReleaseCapturedPipelineDataInfoKHR release{VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR};
        release.pipeline = pipeline;
        n.vk.vkReleaseCapturedPipelineDataKHR(n.device, &release, nullptr);
        return result;
    }
#endif
    return compile(create.pNext);
}
} // namespace runes::vulkan::detail
