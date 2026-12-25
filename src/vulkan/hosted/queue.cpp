// The producer's end of the render thread's stream (vkstream.h), and that thread.
#include "hosted.h"
#include "../vkworker.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <thread>
#include <time.h>

RwvkStream *rwvk::hosted::stream;
static RwvkWorker *worker;
static std::thread *renderThread;

// With the host's rate: what the main thread waited for, once a second.
static struct { unsigned flushes, finishes; unsigned long long waited, start; } rates;

unsigned long long rwvk::hosted::Nanoseconds()
{
    timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1000000000ull + now.tv_nsec;
}

static const RwvkDispatch dispatch = {
    rwvk::hosted::RenderState, rwvk::hosted::BindTexture, rwvk::hosted::DrawScreen, rwvk::hosted::DrawMesh, rwvk::hosted::PrepareMesh, rwvk::hosted::UploadGeometry,
    rwvk::hosted::ReleaseGeometry, rwvk::hosted::InitTexture, rwvk::hosted::UploadMip, rwvk::hosted::CopyBack, rwvk::hosted::CreateTarget, rwvk::hosted::SelectTarget,
    rwvk::hosted::SetViewport, rwvk::hosted::Clear, rwvk::hosted::Present, rwvk::hosted::Readback, rwvk::hosted::Picture, rwvk::hosted::ConsolePass};

bool rwvk::hosted::OpenQueue()
{
    if (rwvk::hosted::stream) return true;
    rwvk::hosted::stream = rwvkStreamOpen(4u << 20);
    if (!rwvk::hosted::stream) return false;
    if (!host.worker) return true;
    worker = rwvkStreamWorkerOpen(rwvk::hosted::stream, &dispatch);
    if (!worker) return false;
    renderThread = new std::thread([] {
        pthread_setname_np(pthread_self(), "Render");
        if (!rwvkWorkerRun(worker)) {
            fprintf(stderr, "rwvk: invalid stream record\n");
            abort();
        }
    });
    return true;
}

bool rwvkRendererIsOpen() { return rwvk::hosted::stream != NULL; }
bool rwvkRendererThreaded() { return worker != NULL; }
RwvkStream *rwvkRendererStream() { return rwvk::hosted::stream; }

static void Report()
{
    const unsigned long long now = rwvk::hosted::Nanoseconds();
    if (!rates.start) rates.start = now;
    if (now - rates.start < 1000000000ull) return;
    const double seconds = (now - rates.start) / 1e9;
    fprintf(stderr, "rq: %.0f flushes %.0f finishes a second; main thread waited %.0f ms\n", rates.flushes / seconds,
            rates.finishes / seconds, rates.waited / 1e6 / seconds);
    rates = {0, 0, 0, now};
}

static void Wait(RwvkBarrier request)
{
    using rwvk::hosted::host;
    if (!worker) return;
    const unsigned long long start = host.rate ? rwvk::hosted::Nanoseconds() : 0;
    host.waiting("the render thread: a flush or finish");
    if (!rwvkWorkerBarrier(worker, request, host.keepAlive)) {
        fprintf(stderr, "rwvk: invalid barrier %u\n", unsigned(request));
        abort();
    }
    host.waiting(NULL);
    if (!host.rate) return;
    const unsigned long long waited = rwvk::hosted::Nanoseconds() - start;
    (request == RWVK_FLUSH ? rates.flushes : rates.finishes)++;
    rates.waited += waited;
    host.waited(request == RWVK_FLUSH ? RWVK_WAIT_FLUSH : RWVK_WAIT_FINISH, waited);
    Report();
}

void rwvkFinish() { Wait(RWVK_FINISH); }
void rwvkFlush() { Wait(RWVK_FLUSH); }

RwvkStreamResult rwvkTrySend(RwvkOp op, const void *record, uint32_t bytes)
{
    if (!rwvk::hosted::stream) return RWVK_STREAM_INVALID;
    RwvkStreamRef ref;
    RwvkStreamResult result = rwvkStreamEnqueue(rwvk::hosted::stream, op, record, bytes, &ref);
    if (result == RWVK_STREAM_FULL && worker) {
        rwvkFlush();
        result = rwvkStreamEnqueue(rwvk::hosted::stream, op, record, bytes, &ref);
    }
    if (result != RWVK_STREAM_OK) return result;
    if (worker)
        rwvkWorkerNotify(worker);
    else if (!rwvkStreamDrain(rwvk::hosted::stream, &dispatch) || !rwvkStreamReset(rwvk::hosted::stream)) {
        fprintf(stderr, "rwvk: invalid stream record\n");
        abort();
    }
    return result;
}

void rwvkSend(RwvkOp op, const void *record, uint32_t bytes)
{
    if (rwvkTrySend(op, record, bytes) == RWVK_STREAM_OK) return;
    fprintf(stderr, "rwvk: rejected command %u (%u bytes)\n", unsigned(op), bytes);
    abort();
}

void rwvkRendererClose()
{
    if (!worker) return;
    rwvkFlush();
    Wait(RWVK_STOP);
    renderThread->join();
    delete renderThread;
    renderThread = NULL;
    RwvkWorkerStats stats;
    rwvkWorkerClose(worker, &stats);
    worker = NULL;
    if (rwvk::hosted::host.trace)
        fprintf(stderr, "rwvk: worker joined batches=%llu finishes=%llu flushes=%llu\n", (unsigned long long)stats.batches,
                (unsigned long long)stats.finishes, (unsigned long long)stats.flushes);
}
