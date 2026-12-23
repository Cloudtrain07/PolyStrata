// src/poly/npu_xdna_plugin.cpp - Optional runtime-loaded AMD XDNA 2 (XRT) backend shared library.
// Compiled into libstrata_xdna_npu.so only when XRT headers/libs are detected by CMake.
#include "npu_xdna_abi.h"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

struct StrataXdnaDev_s {
    xrt::device dev;
    xrt::hw_context ctx;
    xrt::kernel kern;
    xrt::bo inst_bo[STRATA_XDNA_INST_COUNT];
    size_t inst_words[STRATA_XDNA_INST_COUNT] = {0, 0, 0};
};

struct StrataXdnaBo_s {
    xrt::bo bo;
    size_t bytes = 0;
};

namespace {

bool load_inst_file(xrt::device& dev, xrt::kernel& kern, const char* path, xrt::bo& out_bo, size_t& out_words,
                    std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = std::string("failed to open instruction file: ") + path;
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz & 3) != 0) {
        err = std::string("invalid instruction file size: ") + path;
        return false;
    }
    f.seekg(0);
    std::vector<uint32_t> words((size_t) sz / 4u);
    if (!f.read(reinterpret_cast<char*>(words.data()), sz)) {
        err = std::string("failed to read instruction file: ") + path;
        return false;
    }
    out_words = words.size();
    out_bo = xrt::bo(dev, (size_t) sz, xrt::bo::flags::cacheable, kern.group_id(1));
    out_bo.write(words.data());
    out_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return true;
}

StrataXdnaDev xdna_open(const char* xclbin_path, const char* inst_n1024_path, const char* inst_n2048_path,
                        const char* inst_n4096_path, char* err_buf, size_t err_cap) {
    auto set_err = [&](const std::string& msg) {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "%s", msg.c_str());
        }
    };
    try {
        auto h = std::make_unique<StrataXdnaDev_s>();
        h->dev = xrt::device(0);
        xrt::xclbin xcl{std::string(xclbin_path)};
        auto uuid = h->dev.register_xclbin(xcl);
        h->ctx = xrt::hw_context(h->dev, uuid);
        auto kernels = xcl.get_kernels();
        if (kernels.empty()) {
            set_err("xclbin has no kernels");
            return nullptr;
        }
        h->kern = xrt::kernel(h->ctx, kernels[0].get_name());
        const char* paths[STRATA_XDNA_INST_COUNT] = {inst_n1024_path, inst_n2048_path, inst_n4096_path};
        std::string err;
        for (int s = 0; s < STRATA_XDNA_INST_COUNT; ++s) {
            if (!load_inst_file(h->dev, h->kern, paths[s], h->inst_bo[s], h->inst_words[s], err)) {
                set_err(err);
                return nullptr;
            }
        }
        return h.release();
    } catch (const std::exception& e) {
        set_err(e.what());
        return nullptr;
    } catch (...) {
        set_err("unknown exception opening XDNA 2 NPU");
        return nullptr;
    }
}

void xdna_close(StrataXdnaDev dev) { delete dev; }

StrataXdnaBo xdna_alloc_userptr_bo(StrataXdnaDev dev, void* user_ptr, size_t bytes, int arg_idx) {
    if (!dev || !user_ptr || bytes == 0) return nullptr;
    try {
        auto b = std::make_unique<StrataXdnaBo_s>();
        b->bytes = bytes;
        b->bo = xrt::bo(dev->dev, user_ptr, bytes, xrt::bo::flags::host_only, dev->kern.group_id(arg_idx));
        return b.release();
    } catch (...) {
        return nullptr;
    }
}

void xdna_free_bo(StrataXdnaBo bo) { delete bo; }

int xdna_sync_to_device(StrataXdnaBo bo, size_t bytes, size_t offset) {
    if (!bo) return -1;
    try {
        bo->bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes ? bytes : bo->bytes, offset);
        return 0;
    } catch (...) {
        return -1;
    }
}

int xdna_sync_from_device(StrataXdnaBo bo, size_t bytes, size_t offset) {
    if (!bo) return -1;
    try {
        bo->bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes ? bytes : bo->bytes, offset);
        return 0;
    } catch (...) {
        return -1;
    }
}

int xdna_run_sync(StrataXdnaDev dev, int inst_slot, StrataXdnaBo bo_a, StrataXdnaBo bo_b, StrataXdnaBo bo_c) {
    if (!dev || inst_slot < 0 || inst_slot >= STRATA_XDNA_INST_COUNT || !bo_a || !bo_b || !bo_c) return -1;
    try {
        constexpr unsigned int kOpcode = 3u;
        auto run = dev->kern(kOpcode, dev->inst_bo[inst_slot], dev->inst_words[inst_slot], bo_a->bo, bo_b->bo, bo_c->bo);
        run.wait2();
        return 0;
    } catch (...) {
        return -1;
    }
}

const StrataXdnaApi kApi = {
    STRATA_XDNA_ABI_VERSION,
    &xdna_open,
    &xdna_close,
    &xdna_alloc_userptr_bo,
    &xdna_free_bo,
    &xdna_sync_to_device,
    &xdna_sync_from_device,
    &xdna_run_sync,
};

}  // namespace

extern "C" __attribute__((visibility("default"))) const StrataXdnaApi* strata_xdna_get_api(void) {
    return &kApi;
}
