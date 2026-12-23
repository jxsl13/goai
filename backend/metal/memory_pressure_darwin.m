//go:build darwin && cgo

#include <dispatch/dispatch.h>
#include <stdatomic.h>

static _Atomic int pagedKVMemoryPressure;

int mtl_paged_kv_memory_pressure(void) {
    static dispatch_once_t init;
    static dispatch_source_t source;
    dispatch_once(&init, ^{
        source = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        if (source) {
            dispatch_source_set_event_handler(source, ^{
                unsigned long event = dispatch_source_get_data(source);
                if (event & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL)) {
                    atomic_store_explicit(&pagedKVMemoryPressure, 1, memory_order_relaxed);
                } else if (event & DISPATCH_MEMORYPRESSURE_NORMAL) {
                    atomic_store_explicit(&pagedKVMemoryPressure, 0, memory_order_relaxed);
                }
            });
            dispatch_resume(source);
        }
    });
    return atomic_load_explicit(&pagedKVMemoryPressure, memory_order_relaxed);
}
