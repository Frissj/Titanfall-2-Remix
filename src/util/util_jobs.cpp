#include "util_jobs.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <thread>
#include <vector>

#include "log/log.h"
#include "thread.h"
#include "util_env.h"
#include "util_error.h"
#include "util_string.h"

namespace dxvk::jobs {

  namespace {
    constexpr size_t kPooledJobs = 2048;
    constexpr size_t kPriorities = size_t(Priority::Count);

    int64_t nowNs() {
      return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    struct Stat {
      const char* name = nullptr;
      uint32_t jobs = 0;
      int64_t runNs = 0, waitNs = 0, worstWaitNs = 0;
    };

    thread_local Counter* t_current = nullptr;
  }

  // ponytail: one lock around all queues, one queue per worker if thousands of jobs per frame ever wait for it
  struct Scheduler {
    dxvk::mutex mutex;
    dxvk::condition_variable wake;
    std::array<Job*, kPriorities> first {}, last {};
    uint32_t sleeping = 0;
    bool stopping = false;

    sync::Spinlock freeLock;
    std::unique_ptr<Job[]> storage;
    Job* free = nullptr;
    std::atomic<uint32_t> unpooled { 0 };

    dxvk::mutex lifeMutex;
    uint32_t users = 0;
    std::vector<std::thread> threads;
    std::atomic<uint32_t> workers { 0 }, width { 1 };

    sync::Spinlock statLock;
    std::array<Stat, 48> stats {};

    Scheduler() : storage(new Job[kPooledJobs]) {
      for (size_t i = 0; i < kPooledJobs; ++i) {
        storage[i].next = free;
        free = &storage[i];
      }
    }

    static bool within(const Counter* counter, const Counter* wanted) {
      while (counter != nullptr && counter != wanted)
        counter = counter->m_parent;
      return counter != nullptr;
    }

    // Takes the most urgent job, or the most urgent one that counts towards the wanted counter. Mutex held.
    Job* take(const Counter* wanted) {
      for (size_t p = 0; p < kPriorities; ++p) {
        Job* before = nullptr;
        for (Job* job = first[p]; job != nullptr; before = job, job = job->next) {
          if (wanted != nullptr && !within(job->counter, wanted))
            continue;
          (before != nullptr ? before->next : first[p]) = job->next;
          if (last[p] == job)
            last[p] = before;
          job->next = nullptr;
          return job;
        }
      }
      return nullptr;
    }

    void enqueue(Job* list) {
      const int64_t now = nowNs();
      uint32_t added = 0, toWake = 0;
      {
        std::lock_guard<dxvk::mutex> lock(mutex);
        while (list != nullptr) {
          Job* const job = std::exchange(list, list->next);
          const size_t p = size_t(job->priority);
          job->next = nullptr;
          job->readyNs = now;
          (last[p] != nullptr ? last[p]->next : first[p]) = job;
          last[p] = job;
          ++added;
        }
        toWake = std::min({ added, sleeping, 4u });   // each of them wakes another while there is work
      }
      while (toWake-- != 0)
        wake.notify_one();
    }

    void finish(Counter* counter) {
      while (counter != nullptr) {
        Counter* const parent = counter->m_parent;   // whoever flushes may take the counter away once it is done
        Job* waiting = nullptr;
        bool failed;
        {
          std::lock_guard<sync::Spinlock> lock(counter->m_lock);
          failed = counter->m_failed.load(std::memory_order_relaxed);
          if (counter->m_value.fetch_sub(1, std::memory_order_acq_rel) == 1)
            waiting = std::exchange(counter->m_waiting, nullptr);
        }
        if (waiting != nullptr) {
          if (failed)
            for (Job* j = waiting; j != nullptr; j = j->next) j->skip = true;
          enqueue(waiting);
        }
        counter = parent;
      }
    }

    void submit(Job* job, Counter* wait) {
      job->skip = false;
      for (Counter* c = job->counter; c != nullptr; c = c->m_parent)
        c->m_value.fetch_add(1, std::memory_order_relaxed);
      if (wait != nullptr) {
        std::lock_guard<sync::Spinlock> lock(wait->m_lock);
        if (!wait->done()) {
          job->next = std::exchange(wait->m_waiting, job);
          return;
        }
        job->skip = wait->m_failed.load(std::memory_order_relaxed);
      }
      job->next = nullptr;
      enqueue(job);
    }

    void execute(Job* job) {
      const int64_t start = nowNs();
      Counter* const counter = job->counter;
      Counter* const outer = std::exchange(t_current, counter);
      bool failed = job->skip;
      try {
        job->invoke(job->storage, !job->skip);
      } catch (const DxvkError& e) {
        failed = true;
        Logger::err(str::format("[Jobs] ", job->name, " failed: ", e.message()));
      } catch (const std::exception& e) {
        failed = true;
        Logger::err(str::format("[Jobs] ", job->name, " failed: ", e.what()));
      }
      if (failed)
        for (Counter* c = counter; c != nullptr; c = c->m_parent)
          c->m_failed.store(true, std::memory_order_relaxed);   // seen under the lock that finish takes
      t_current = outer;
      note(job->name, nowNs() - start, start - job->readyNs);
      release(job);
      finish(counter);
    }

    void note(const char* name, int64_t runNs, int64_t waitNs) {
      std::lock_guard<sync::Spinlock> lock(statLock);
      for (Stat& s : stats) {
        if (s.name != nullptr && s.name != name)
          continue;
        s.name = name;
        ++s.jobs;
        s.runNs += runNs;
        s.waitNs += waitNs;
        s.worstWaitNs = std::max(s.worstWaitNs, waitNs);
        return;
      }
    }

    Job* allocate() {
      {
        std::lock_guard<sync::Spinlock> lock(freeLock);
        if (free != nullptr)
          return std::exchange(free, free->next);
      }
      unpooled.fetch_add(1, std::memory_order_relaxed);
      Job* const job = new Job();
      job->pooled = false;
      return job;
    }

    void release(Job* job) {
      if (!job->pooled) {
        delete job;
        return;
      }
      std::lock_guard<sync::Spinlock> lock(freeLock);
      job->next = std::exchange(free, job);
    }

    void work() {
      std::unique_lock<dxvk::mutex> lock(mutex);
      while (true) {
        if (Job* const job = take(nullptr)) {
          const bool more = sleeping != 0 && std::any_of(first.begin(), first.end(), [](const Job* j) { return j != nullptr; });
          lock.unlock();
          if (more)
            wake.notify_one();
          execute(job);
          lock.lock();
        } else if (stopping) {
          return;
        } else {
          ++sleeping;
          wake.wait(lock);
          --sleeping;
        }
      }
    }

    bool flush(Counter& counter) {
      while (!counter.done()) {
        Job* job;
        {
          std::lock_guard<dxvk::mutex> lock(mutex);
          job = take(&counter);
        }
        if (job != nullptr) {
          execute(job);
          continue;
        }
        // The last ones are running elsewhere, and may still start children: look again after a moment.
        for (uint32_t i = 0; i < 1000u && !counter.done(); ++i)
          YieldProcessor();
        if (!counter.done())
          dxvk::this_thread::yield();
      }
      // The one that finished it may still be holding the lock.
      std::lock_guard<sync::Spinlock> lock(counter.m_lock);
      return !counter.m_failed.exchange(false, std::memory_order_relaxed);
    }
  };

  static Scheduler& scheduler() {
    // Never destroyed: a thread may still finish something while the process goes down.
    static Scheduler* const s = new Scheduler();
    return *s;
  }

  void start(uint32_t workers) {
    Scheduler& s = scheduler();
    std::lock_guard<dxvk::mutex> life(s.lifeMutex);
    if (s.users++ != 0)
      return;
    s.stopping = false;
    s.workers = std::max(1u, workers);
    s.width = s.workers.load();
    for (uint32_t i = 0; i < s.workers; ++i) {
      s.threads.emplace_back([&s, i] {
        env::setThreadName(str::format("rtx-worker-", i));
        s.work();
      });
    }
  }

  void stop() {
    Scheduler& s = scheduler();
    std::lock_guard<dxvk::mutex> life(s.lifeMutex);
    if (s.users == 0 || --s.users != 0)
      return;
    {
      std::lock_guard<dxvk::mutex> lock(s.mutex);
      s.stopping = true;
    }
    s.wake.notify_all();
    for (std::thread& t : s.threads)
      t.join();
    s.threads.clear();
    s.workers = 0;
    s.width = 1;
  }

  void setWidth(uint32_t threads) {
    Scheduler& s = scheduler();
    s.width = std::clamp(threads, 1u, s.workers + 1u);
  }

  uint32_t width() { return scheduler().width.load(std::memory_order_relaxed); }
  Counter* current() { return t_current; }
  Job* allocate() { return scheduler().allocate(); }
  void submit(Job* job, Counter* wait) { scheduler().submit(job, wait); }
  bool flush(Counter& counter) { return scheduler().flush(counter); }

  void logStats(double seconds, uint32_t frames) {
    Scheduler& s = scheduler();
    std::array<Stat, 48> stats;
    {
      std::lock_guard<sync::Spinlock> lock(s.statLock);
      stats = std::exchange(s.stats, {});
    }
    const double perFrame = 1.0 / std::max(1u, frames);
    int64_t busyNs = 0;
    std::string list;
    for (const Stat& stat : stats) {
      if (stat.name == nullptr)
        break;
      busyNs += stat.runNs;
      list += str::format(" ", stat.name, "{jobs=", stat.jobs * perFrame, " us=", int64_t(stat.runNs * perFrame / 1000.0),
        " waited=", stat.waitNs / 1000 / std::max(1u, stat.jobs), " worst=", stat.worstWaitNs / 1000, "}");
    }
    Logger::info(str::format("[Jobs] workers=", s.workers.load(), " width=", s.width.load(),
      " busyPct=", 100.0 * busyNs / (seconds * 1.0e9 * std::max(1u, s.workers.load())),
      " unpooled=", s.unpooled.exchange(0), " perFrame:", list));
  }

  bool selfTest() {
    bool ok = true;
    const auto check = [&ok](bool condition, const char* what) {
      if (!condition)
        Logger::err(str::format("[Jobs] self-test failed: ", what));
      ok &= condition;
    };

    // Every item once, for loops shorter and longer than the pool, also when jobs run out of storage.
    for (const uint32_t count : { 0u, 1u, 7u, 5000u }) {
      std::vector<std::atomic<uint32_t>> hits(count);
      Counter counter;
      for (uint32_t i = 0; i < count; i += 1000u)
        parallelFor("test.loop", Priority::RenderPath, std::min(1000u, count - i), 3u, [&hits, i](uint32_t k) { ++hits[i + k]; }, counter);
      flush(counter);
      check(std::all_of(hits.begin(), hits.end(), [](const std::atomic<uint32_t>& h) { return h == 1u; }), "a loop missed or repeated an item");
    }
    {
      std::atomic<uint32_t> ran { 0 };
      Counter counter;
      for (uint32_t i = 0; i < 3u * kPooledJobs; ++i)
        run("test.many", Priority::Latent, [&ran] { ++ran; }, counter);
      flush(counter);
      check(ran == 3u * kPooledJobs, "jobs were lost when the pool ran out");
    }
    // Stages stay in order, an empty one in between changes nothing, and children count for their parent's stage.
    for (uint32_t round = 0; round < 200u; ++round) {
      std::atomic<uint32_t> a { 0 }, b { 0 };
      bool ordered = true, last = false;
      {
        Graph graph(Priority::CriticalPath);
        graph.parallelFor("test.first", 20u, 1u, [&a](uint32_t) { ++a; });
        graph.next().parallelFor("test.empty", 0u, 1u, [](uint32_t) { });
        graph.next().run("test.parent", [&a, &b, &ordered] {
          ordered &= a == 20u;
          parallelFor("test.child", Priority::Immediate, 20u, 1u, [&b](uint32_t) { ++b; }, *current());
        });
        graph.next().run("test.last", [&b, &ordered, &last] { ordered &= b == 20u; last = true; });
        for (uint32_t i = 0; i < 12u; ++i)   // more stages than the graph has room for at once
          graph.next().run("test.stage", [&ordered, &last] { ordered &= last; });
      }
      check(ordered && last, "a stage started before the one ahead of it was finished");
      if (!ok)
        break;
    }
    // A failing job still lets its counter reach zero, and what waited for it does not run.
    {
      Counter all, counter(&all), after(&all);
      bool ran = false;
      run("test.throws", Priority::RenderPath, [] { throw DxvkError("on purpose"); }, counter);
      run("test.last", Priority::RenderPath, [&ran] { ran = true; }, after, &counter);
      check(!flush(all) && !ran, "a job ran on what a failed one left");
      check(!flush(counter) && counter.done() && current() == nullptr, "a failed job left its counter behind");
      check(flush(counter), "a counter stayed failed after it was flushed");
    }
    Logger::info(str::format("[Jobs] self-test ", ok ? "passed" : "FAILED"));
    return ok;
  }

}
