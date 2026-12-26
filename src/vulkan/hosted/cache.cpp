// Two files in the host's cache folder:
//  - pipelines-<vendor>-<device>-<uuid>.bin, the driver's own pipeline cache for this device and driver build;
//  - programs.txt, the pipelines the draws made (pipelines.cpp), a line each with its check. The same on every
//    device. A line that isn't one of ours is dropped.
#include "hosted.h"
#include <algorithm>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rwvk { namespace hosted {
rwvk::PipelineCache pipelineCache;

static bool enabled, grown;
static int savedFrame;
static std::string cachePath, listPath;
static std::vector<std::string> listed; // Sorted.
static const size_t LIMIT = 4096;

static uint32_t Check(const std::string &entry)
{
    uint32_t hash = 2166136261u; // FNV-1a
    for (const char *at = host.listHeader; *at; ++at) hash = (hash ^ uint8_t(*at)) * 16777619u;
    for (char c : entry) hash = (hash ^ uint8_t(c)) * 16777619u;
    return hash;
}

static bool Entry(const char *line, std::string &entry)
{
    const size_t length = strlen(line);
    if (length < 10 || line[length - 9] != ' ') return false;
    for (size_t i = length - 8; i < length; ++i)
        if (!isxdigit(uint8_t(line[i]))) return false;
    entry.assign(line, length - 9);
    return strtoul(line + length - 8, NULL, 16) == Check(entry) && PipelineEntryValid(entry.c_str());
}

static std::string Line(const std::string &entry)
{
    char check[16];
    snprintf(check, sizeof(check), " %08x\n", Check(entry));
    return entry + check;
}

static void LoadList()
{
    for (uint32_t i = 0; i < host.pipelineCount; ++i)
        if (PipelineEntryValid(host.pipelines[i])) listed.push_back(host.pipelines[i]);
    bool current = false;
    size_t dropped = 0;
    if (FILE *file = fopen(listPath.c_str(), "r")) {
        char line[512];
        std::string entry;
        current = fgets(line, sizeof(line), file) && !strncmp(line, host.listHeader, strlen(host.listHeader));
        while (current && fgets(line, sizeof(line), file)) {
            line[strcspn(line, "\r\n")] = 0;
            if (!*line) continue;
            if (listed.size() < LIMIT && Entry(line, entry)) listed.push_back(entry);
            else ++dropped;
        }
        fclose(file);
    }
    std::sort(listed.begin(), listed.end());
    listed.erase(std::unique(listed.begin(), listed.end()), listed.end());
    if (dropped) fprintf(stderr, "rwvk: %zu damaged lines dropped from %s\n", dropped, listPath.c_str());
    if (!current || dropped)
    {
        std::string text = std::string(host.listHeader) + "\n";
        for (const std::string &entry : listed) text += Line(entry);
        rwvk::writeFile(listPath, text.data(), text.size());
    }
}

void OpenCache()
{
    const char *place = host.cacheFolder();
    enabled = place != NULL;
    if (enabled) {
        const std::string folder = place;
#ifdef _WIN32
        mkdir(folder.c_str());
#else
        mkdir(folder.c_str(), 0755);
#endif
        char name[64];
        snprintf(name, sizeof(name), "/pipelines-%04x-%04x-", properties.vendorID, properties.deviceID);
        cachePath = folder + name;
        for (uint8_t byte : properties.pipelineCacheUUID) {
            snprintf(name, sizeof(name), "%02x", byte);
            cachePath += name;
        }
        cachePath += ".bin";
        listPath = folder + "/programs.txt";
        LoadList();
    }
    const size_t bytes = pipelineCache.open(device, properties, cachePath);
    if (host.trace) fprintf(stderr, "rwvk: pipeline cache %zu bytes, %zu pipelines listed\n", bytes, listed.size());
}

const std::vector<std::string> &ListedPipelines() { return listed; }

void CacheGrew() { grown = true; }

void NotePipeline(const std::string &entry)
{
    grown = true;
    if (!enabled || listed.size() >= LIMIT) return;
    const auto at = std::lower_bound(listed.begin(), listed.end(), entry);
    if (at != listed.end() && *at == entry) return;
    listed.insert(at, entry);
    const std::string line = Line(entry), path = listPath;
    warmer.run([line, path] {
        if (FILE *file = fopen(path.c_str(), "a")) {
            fputs(line.c_str(), file);
            fclose(file);
        }
    });
}

// On the warmer's thread, and only once it has nothing else to do: writing to an SD card takes long.
void SaveCache(int frame)
{
    if (!enabled || !grown || frame - savedFrame < 300 || warmer.busy()) return;
    grown = false;
    savedFrame = frame;
    warmer.run([] { pipelineCache.save(); });
}

// After WarmStop.
void CloseCache()
{
    if (enabled && grown) pipelineCache.save();
    pipelineCache.close();
}
} } // namespace rwvk::hosted
