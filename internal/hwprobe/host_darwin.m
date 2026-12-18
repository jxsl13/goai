//go:build darwin && cgo

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/ps/IOPSKeys.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include "host_darwin.h"

static int numeric_property(CFTypeRef value, int lower, int upper, int fallback) {
    int64_t number;
    if (value == NULL || CFGetTypeID(value) != CFNumberGetTypeID() ||
        CFNumberIsFloatType((CFNumberRef)value) ||
        !CFNumberGetValue((CFNumberRef)value, kCFNumberSInt64Type, &number) ||
        number < lower || number > upper) {
        return fallback;
    }
    return (int)number;
}

static int gpu_utilization(CFTypeRef stats) {
    if (stats == NULL || CFGetTypeID(stats) != CFDictionaryGetTypeID()) return -1;
    return numeric_property(CFDictionaryGetValue((CFDictionaryRef)stats, CFSTR("Device Utilization %")), 0, 100, -1);
}

int goai_read_registry_fixture(const void *data, size_t length, int *cores, int *utilization) {
    CFDataRef bytes = CFDataCreate(kCFAllocatorDefault, data, (CFIndex)length);
    if (!bytes) return 0;
    CFPropertyListRef plist = CFPropertyListCreateWithData(kCFAllocatorDefault, bytes,
        kCFPropertyListImmutable, NULL, NULL);
    CFRelease(bytes);
    if (!plist) return 0;
    bool valid = CFGetTypeID(plist) == CFDictionaryGetTypeID();
    if (valid) {
        CFDictionaryRef properties = (CFDictionaryRef)plist;
        *cores = numeric_property(CFDictionaryGetValue(properties, CFSTR("gpu-core-count")), 1, INT32_MAX, 0);
        *utilization = gpu_utilization(CFDictionaryGetValue(properties, CFSTR("PerformanceStatistics")));
    }
    CFRelease(plist);
    return valid;
}

static bool registry_matches(io_registry_entry_t entry, uint64_t registryID) {
    uint64_t id;
    if (IORegistryEntryGetRegistryEntryID(entry, &id) == KERN_SUCCESS && id == registryID) return true;
    io_iterator_t ancestors;
    if (IORegistryEntryCreateIterator(entry, kIOServicePlane, kIORegistryIterateParents | kIORegistryIterateRecursively,
                                      &ancestors) != KERN_SUCCESS) return false;
    bool match = false;
    io_registry_entry_t parent;
    while ((parent = IOIteratorNext(ancestors))) {
        match = IORegistryEntryGetRegistryEntryID(parent, &id) == KERN_SUCCESS && id == registryID;
        IOObjectRelease(parent);
        if (match) break;
    }
    IOObjectRelease(ancestors);
    return match;
}

static void read_gpu(uint64_t registryID, goai_host_snapshot *out) {
    io_iterator_t services;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"),
                                     &services) != KERN_SUCCESS) return;
    io_service_t accel = IO_OBJECT_NULL, entry;
    unsigned count = 0;
    while ((entry = IOIteratorNext(services))) {
        count++;
        if (registry_matches(entry, registryID)) {
            if (accel) IOObjectRelease(accel);
            accel = entry;
            break;
        }
        if (accel == IO_OBJECT_NULL) accel = entry;
        else IOObjectRelease(entry);
    }
    IOObjectRelease(services);
    if (!accel) return;
    if (count == 1 || registry_matches(accel, registryID)) {
        CFTypeRef cores = IORegistryEntrySearchCFProperty(accel, kIOServicePlane, CFSTR("gpu-core-count"),
            kCFAllocatorDefault, kIORegistryIterateParents | kIORegistryIterateRecursively);
        CFTypeRef stats = IORegistryEntryCreateCFProperty(accel, CFSTR("PerformanceStatistics"),
                                                         kCFAllocatorDefault, 0);
        out->cores = numeric_property(cores, 1, INT32_MAX, 0);
        out->utilization = gpu_utilization(stats);
        if (cores) CFRelease(cores);
        if (stats) CFRelease(stats);
    }
    IOObjectRelease(accel);
}

int goai_read_host(uint64_t registryID, goai_host_snapshot *out) {
    @autoreleasepool {
        size_t size = sizeof(out->physical);
        if (sysctlbyname("hw.memsize", &out->physical, &size, NULL, 0) != 0 || !out->physical) return 1;
        size = sizeof(out->osVersion);
        if (sysctlbyname("kern.osproductversion", out->osVersion, &size, NULL, 0) != 0) return 2;

        mach_port_t host = mach_host_self();
        vm_size_t pageSize = 0;
        vm_statistics64_data_t vm = {};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        kern_return_t stats = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
        kern_return_t pages = host_page_size(host, &pageSize);
        mach_port_deallocate(mach_task_self(), host);
        if (stats != KERN_SUCCESS || pages != KERN_SUCCESS || !pageSize) return 3;
        out->pageSize = pageSize;
        out->freePages = vm.free_count;
        out->inactivePages = vm.inactive_count;
        out->purgeablePages = vm.purgeable_count;
        out->speculativePages = vm.speculative_count;
        out->wiredPages = vm.wire_count;
        out->compressorPages = vm.compressor_page_count;
        out->anonymousPages = vm.internal_page_count;
        out->fileBackedPages = vm.external_page_count;

        out->utilization = -1;
        read_gpu(registryID, out);
        NSProcessInfo *process = NSProcessInfo.processInfo;
        out->thermal = (int)process.thermalState;
        if (@available(macOS 12.0, *)) out->lowPower = process.lowPowerModeEnabled;
        CFTypeRef power = IOPSCopyPowerSourcesInfo();
        if (power) {
            CFStringRef source = IOPSGetProvidingPowerSourceType(power);
            out->onBattery = source && CFEqual(source, CFSTR(kIOPSBatteryPowerValue));
            CFRelease(power);
        }
        return 0;
    }
}
