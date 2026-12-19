/*
 * Minimal CUDA Driver API VMM allocation granularity probe for pte-flavors.
 * Compile: nvcc -O2 csrc/cuda_vmm_probe.cu -lcuda -o /tmp/cuda_vmm_probe
 */
#include <cuda.h>
#include <stdio.h>

int main(void) {
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) {
        printf("{\"ok\": false, \"error\": \"cuInit failed: %d\"}\n", (int)r);
        return 1;
    }
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
        printf("{\"ok\": false, \"error\": \"cuDeviceGet failed\"}\n");
        return 1;
    }
    char name[256] = {0};
    cuDeviceGetName(name, sizeof(name), dev);
    int vmm_supported = 0;
    cuDeviceGetAttribute(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
    int driver_ver = 0;
    cuDriverGetVersion(&driver_ver);

    size_t gran_min = 0, gran_rec = 0;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    if (vmm_supported) {
        cuMemGetAllocationGranularity(&gran_min, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        cuMemGetAllocationGranularity(&gran_rec, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    }
    const size_t qwen3_8b_gate_bytes = 12288ULL * 4096ULL * 2ULL; /* 96 MiB BF16 */
    const double row_bytes = 4096.0 * 2.0;
    printf("{\n");
    printf("  \"ok\": true,\n");
    printf("  \"device\": \"%s\",\n", name);
    printf("  \"cuda_driver_version\": %d,\n", driver_ver);
    printf("  \"vmm_supported\": %s,\n", vmm_supported ? "true" : "false");
    printf("  \"granularity_minimum_bytes\": %zu,\n", gran_min);
    printf("  \"granularity_recommended_bytes\": %zu,\n", gran_rec);
    printf("  \"granularity_mib\": %.3f,\n", (double)gran_min / (1024.0 * 1024.0));
    printf("  \"ratio_vs_linux_4k\": %.1f,\n", (double)gran_min / 4096.0);
    printf("  \"ratio_vs_macos_16k\": %.1f,\n", (double)gran_min / 16384.0);
    printf("  \"qwen3_8b_gate_proj_granules\": %zu,\n", gran_min ? (qwen3_8b_gate_bytes / gran_min) : 0);
    printf("  \"qwen3_8b_rows_per_granule\": %.1f\n", gran_min ? ((double)gran_min / row_bytes) : 0.0);
    printf("}\n");
    return 0;
}
