#pragma once
#include "vkstream.h"

// One producer, one consumer. Run on the graphics thread with its context
// current. Stop and join that thread before closing the worker or stream.
struct RwvkWorker;
enum RwvkBarrier { RWVK_FINISH, RWVK_FLUSH, RWVK_STOP };
struct RwvkWorkerStats { uint64_t batches, finishes, flushes; };
#define RWVK_WORKER_API __attribute__((visibility("default")))
extern "C" {
RWVK_WORKER_API RwvkWorker *rwvkStreamWorkerOpen(RwvkStream *stream, const RwvkDispatch *target);
RWVK_WORKER_API bool rwvkWorkerRun(RwvkWorker *worker);
RWVK_WORKER_API void rwvkWorkerNotify(RwvkWorker *worker);
// Idle runs on the waiting thread every 100 ms of a long wait.
RWVK_WORKER_API bool rwvkWorkerBarrier(RwvkWorker *worker, RwvkBarrier request, void (*idle)() = nullptr);
RWVK_WORKER_API void rwvkWorkerClose(RwvkWorker *worker, RwvkWorkerStats *out);
}
#undef RWVK_WORKER_API
