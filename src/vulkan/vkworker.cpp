#include "vkworker.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <new>

struct RwvkWorker {
    RwvkStream *stream;
    RwvkDispatch target;
    RwvkWorkerStats stats = {};
    std::mutex mutex;
    std::condition_variable work, done;
    std::atomic<bool> notified{false};
    RwvkBarrier barrier = RWVK_FINISH;
    bool requested = false, stopped = false, failed = false;
};

RwvkWorker *rwvkStreamWorkerOpen(RwvkStream *stream, const RwvkDispatch *target)
{
    if (!stream || !target) return nullptr;
    auto *w = new (std::nothrow) RwvkWorker;
    if (w) {
        w->stream = stream;
        w->target = *target;
    }
    return w;
}

void rwvkWorkerNotify(RwvkWorker *w)
{
    // Coalesce notifications until the consumer takes this batch. On the
    // first one, rendezvous with its wait predicate to avoid a lost wakeup.
    if (w->notified.exchange(true, std::memory_order_release)) return;
    std::lock_guard<std::mutex> lock(w->mutex);
    w->work.notify_one();
}

bool rwvkWorkerBarrier(RwvkWorker *w, RwvkBarrier request, void (*idle)())
{
    if (!w || unsigned(request) > RWVK_STOP) return false;
    std::unique_lock<std::mutex> lock(w->mutex);
    if (w->requested || w->stopped) return false;
    w->barrier = request;
    w->requested = true;
    w->work.notify_one();
    const auto finished = [w] { return !w->requested || w->stopped; };
    while (idle && !w->done.wait_for(lock, std::chrono::milliseconds(100), finished)) {
        lock.unlock();
        idle();
        lock.lock();
    }
    w->done.wait(lock, finished);
    return !w->failed;
}

bool rwvkWorkerRun(RwvkWorker *w)
{
    std::unique_lock<std::mutex> lock(w->mutex);
    while (!w->stopped) {
        w->work.wait(lock, [w] { return w->requested || w->notified.load(std::memory_order_acquire); });
        // A request submitted during a drain needs its own drain. Never
        // acknowledge it just because a previous batch happened to end.
        const bool ack = w->requested;
        const RwvkBarrier request = w->barrier;
        w->notified.exchange(false, std::memory_order_acquire);
        lock.unlock();
        ++w->stats.batches;
        bool ok = rwvkStreamDrain(w->stream, &w->target);
        if (ok && ack && request == RWVK_FLUSH) {
            ok = rwvkStreamReset(w->stream);
            ++w->stats.flushes;
        }
        if (ok && ack && request == RWVK_FINISH) ++w->stats.finishes;
        lock.lock();
        if (!ok || ack) {
            w->failed = !ok;
            w->stopped = !ok || request == RWVK_STOP;
            w->requested = false;
            w->done.notify_one();
        }
    }
    return !w->failed;
}

void rwvkWorkerClose(RwvkWorker *w, RwvkWorkerStats *out)
{
    if (!w) return;
    if (out) *out = w->stats;
    delete w;
}
