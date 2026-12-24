// Pipelines made ahead of the draws that need them, by a thread of their own, and the driver's
// pipeline cache on disk. One made in the middle of a frame stalls that frame. For all renderers
// of this library; what a pipeline is and which ones are worth making is theirs.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

namespace rwvk {

#define RWVK_SHARED __attribute__((visibility("default")))

// All but the jobs themselves is called by the thread that draws.
struct RWVK_SHARED Warmer
{
	typedef std::function<VkPipeline(void)> Make;	// runs on the thread. May return nil
	typedef std::pair<std::string, Make> Job;	// with the pipeline's key
	typedef std::pair<std::string, VkPipeline> Made;

	Warmer(void);
	// In this order, before (first) or after what's queued already. Those known already are left out.
	void queue(const std::vector<Job> &jobs, bool first);
	// What was finished since the last call. The caller owns them
	std::vector<Made> take(void);
	// A draw needs this one now: waits for it if it's being made, else takes it off the queue.
	// If take doesn't have it then, the caller makes it.
	void settle(const std::string &key);
	// Takes matching ones off the queue and waits for the one being made if it matches
	void forget(const std::function<bool(const std::string&)> &match);
	// Something slow, like writing a file. After all pipelines
	void run(const std::function<void(void)> &task);
	bool busy(void);	// something is queued or running
	// Ends the thread: queued pipelines are dropped, tasks are done. Another job starts it again.
	void stop(void);
private:
	struct State;
	State *state;	// never destroyed: an exit without a stop would destroy it under the thread
	static void loop(State *s);
	void start(void);
};

// The driver's cache. A file that another device or driver wrote isn't used.
struct RWVK_SHARED PipelineCache
{
	VkDevice device;
	VkPipelineCache cache;
	std::string path;
	uint64_t written;	// hash of what the file has

	// No path: nothing on disk. Returns the size that was read
	size_t open(VkDevice device, const VkPhysicalDeviceProperties &props, const std::string &path);
	void save(void);	// on any thread, one at a time. Only writes what's new
	void close(void);	// doesn't save
};

RWVK_SHARED bool readFile(const std::string &path, std::vector<uint8_t> *data);
// Under another name first, so that there is never half a file
RWVK_SHARED bool writeFile(const std::string &path, const void *data, size_t size);

}
