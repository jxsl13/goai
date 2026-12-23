#ifndef GOAI_HOST_DARWIN_H
#define GOAI_HOST_DARWIN_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t physical, pageSize;
    uint64_t freePages, inactivePages, purgeablePages, speculativePages;
    uint64_t wiredPages, compressorPages, anonymousPages, fileBackedPages;
    int cores, utilization, thermal, lowPower, onBattery;
    char osVersion[64];
} goai_host_snapshot;

int goai_read_host(uint64_t registryID, goai_host_snapshot *host);
int goai_read_registry_fixture(const void *data, size_t length, int *cores, int *utilization);

#endif
