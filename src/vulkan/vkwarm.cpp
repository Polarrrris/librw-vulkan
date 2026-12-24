// Pipelines made ahead and the driver's pipeline cache, for all renderers of this library.
#include "vkwarm.h"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif
#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#endif

namespace rwvk {

struct Warmer::State
{
	std::mutex mutex;
	std::condition_variable work, done;
	std::deque<Job> jobs;
	std::deque<std::function<void(void)>> tasks;
	std::vector<Made> made;
	std::string building;
	bool making, running, stop;
	std::thread *thread;
};

Warmer::Warmer(void)
 : state(new State())
{
}

void
Warmer::loop(State *s)
{
#ifdef __linux__
	setpriority(PRIO_PROCESS, syscall(SYS_gettid), 5);	// the game comes first
#endif
	std::unique_lock<std::mutex> lock(s->mutex);
	for(;;){
		s->work.wait(lock, [s]{ return s->stop || !s->jobs.empty() || !s->tasks.empty(); });
		if(s->stop)
			return;
		if(s->jobs.empty()){
			std::function<void(void)> task;
			task.swap(s->tasks.front());
			s->tasks.pop_front();
			s->running = true;
			lock.unlock();
			task();
			lock.lock();
			s->running = false;
			continue;
		}
		Job job;
		std::swap(job, s->jobs.front());
		s->jobs.pop_front();
		s->building = job.first;
		s->making = true;
		lock.unlock();
		VkPipeline p = job.second();
		lock.lock();
		s->making = false;
		if(p)
			s->made.push_back(Made(job.first, p));
		s->done.notify_all();
	}
}

// with the mutex held
void
Warmer::start(void)
{
	if(state->thread == nullptr)
		state->thread = new std::thread(loop, state);
	state->work.notify_one();
}

void
Warmer::queue(const std::vector<Job> &jobs, bool first)
{
	State *s = state;
	std::lock_guard<std::mutex> lock(s->mutex);
	std::vector<Job> fresh;
	for(const Job &job : jobs){
		bool known = s->making && s->building == job.first;
		for(const Job &j : s->jobs)
			known = known || j.first == job.first;
		for(const Job &j : fresh)
			known = known || j.first == job.first;
		for(const Made &m : s->made)
			known = known || m.first == job.first;
		if(!known)
			fresh.push_back(job);
	}
	if(fresh.empty())
		return;
	s->jobs.insert(first ? s->jobs.begin() : s->jobs.end(), fresh.begin(), fresh.end());
	start();
}

std::vector<Warmer::Made>
Warmer::take(void)
{
	std::vector<Made> made;
	std::lock_guard<std::mutex> lock(state->mutex);
	made.swap(state->made);
	return made;
}

void
Warmer::settle(const std::string &key)
{
	forget([&key](const std::string &k){ return k == key; });
}

void
Warmer::forget(const std::function<bool(const std::string&)> &match)
{
	State *s = state;
	std::unique_lock<std::mutex> lock(s->mutex);
	for(auto j = s->jobs.begin(); j != s->jobs.end();)
		if(match(j->first))
			j = s->jobs.erase(j);
		else
			++j;
	s->done.wait(lock, [s, &match]{ return !(s->making && match(s->building)); });
}

void
Warmer::run(const std::function<void(void)> &task)
{
	std::lock_guard<std::mutex> lock(state->mutex);
	state->tasks.push_back(task);
	start();
}

bool
Warmer::busy(void)
{
	std::lock_guard<std::mutex> lock(state->mutex);
	return state->making || state->running || !state->jobs.empty() || !state->tasks.empty();
}

void
Warmer::stop(void)
{
	State *s = state;
	if(s->thread == nullptr)
		return;
	{
		std::lock_guard<std::mutex> lock(s->mutex);
		s->jobs.clear();
		s->stop = true;
		s->work.notify_one();
	}
	s->thread->join();
	delete s->thread;
	s->thread = nullptr;
	s->stop = false;
	for(const std::function<void(void)> &task : s->tasks)
		task();
	s->tasks.clear();
}

bool
readFile(const std::string &path, std::vector<uint8_t> *data)
{
	data->clear();
	FILE *f = fopen(path.c_str(), "rb");
	if(f == nullptr)
		return false;
	fseek(f, 0, SEEK_END);
	long size = ftell(f);
	fseek(f, 0, SEEK_SET);
	if(size > 0){
		data->resize(size);
		if(fread(data->data(), 1, size, f) != (size_t)size)
			data->clear();
	}
	fclose(f);
	return !data->empty();
}

bool
writeFile(const std::string &path, const void *data, size_t size)
{
	std::string tmp = path + ".tmp-" + std::to_string((long)getpid());
	FILE *f = fopen(tmp.c_str(), "wb");
	if(f == nullptr)
		return false;
	bool ok = fwrite(data, 1, size, f) == size;
	ok = fclose(f) == 0 && ok;
#ifdef _WIN32
	if(ok) remove(path.c_str());	// rename doesn't replace
#endif
	ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
	if(!ok)
		remove(tmp.c_str());
	return ok;
}

static uint64_t
hashBytes(const std::vector<uint8_t> &data)
{
	uint64_t h = 14695981039346656037ull;	// FNV-1a
	for(uint8_t b : data)
		h = (h ^ b)*1099511628211ull;
	return h;
}

size_t
PipelineCache::open(VkDevice dev, const VkPhysicalDeviceProperties &props, const std::string &file)
{
	device = dev;
	cache = VK_NULL_HANDLE;
	path = file;
	std::vector<uint8_t> data;
	if(!path.empty())
		readFile(path, &data);
	// The driver should check this itself
	VkPipelineCacheHeaderVersionOne h;
	if(data.size() < sizeof(h))
		data.clear();
	else{
		memcpy(&h, data.data(), sizeof(h));
		if(h.headerSize < sizeof(h) || h.headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE ||
		   h.vendorID != props.vendorID || h.deviceID != props.deviceID ||
		   memcmp(h.pipelineCacheUUID, props.pipelineCacheUUID, VK_UUID_SIZE) != 0)
			data.clear();
	}
	written = hashBytes(data);
	VkPipelineCacheCreateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
	info.initialDataSize = data.size();
	info.pInitialData = data.empty() ? nullptr : data.data();
	if(vkCreatePipelineCache(device, &info, nullptr, &cache) != VK_SUCCESS){
		info.initialDataSize = 0;
		info.pInitialData = nullptr;
		data.clear();
		if(vkCreatePipelineCache(device, &info, nullptr, &cache) != VK_SUCCESS)
			cache = VK_NULL_HANDLE;
	}
	return data.size();
}

void
PipelineCache::save(void)
{
	size_t size = 0;
	if(path.empty() || cache == VK_NULL_HANDLE ||
	   vkGetPipelineCacheData(device, cache, &size, nullptr) != VK_SUCCESS || size == 0)
		return;
	std::vector<uint8_t> data(size);
	// it may have grown since: VK_INCOMPLETE, the next save has it
	if(vkGetPipelineCacheData(device, cache, &size, data.data()) != VK_SUCCESS)
		return;
	data.resize(size);
	uint64_t hash = hashBytes(data);
	if(hash != written && writeFile(path, data.data(), size))
		written = hash;
}

void
PipelineCache::close(void)
{
	if(cache) vkDestroyPipelineCache(device, cache, nullptr);
	cache = VK_NULL_HANDLE;
}

}
