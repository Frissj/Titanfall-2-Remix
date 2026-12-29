#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

#include "sync/sync_spinlock.h"

// The CPU scheduler. Everything that wants another core goes through here, see ARCHITECTURE_JOBS.md.
//
// A job waits for a Counter, never for another job, and never sleeps in the middle: it is queued once
// its counter reaches zero. A thread that needs a result flushes the counter, which runs the jobs it waits for.
namespace dxvk::jobs {

  // Workers always take the most urgent job that is ready.
  enum class Priority : uint32_t { Immediate, CriticalPath, RenderPath, Latent, Count };

  struct Job;

  // How many jobs are unfinished, and who waits for them. A counter with a parent counts towards that as well.
  // It must live until it has been flushed, or until its parent has.
  class Counter {
  public:
    explicit Counter(Counter* parent = nullptr) : m_parent(parent) { }
    Counter(const Counter&) = delete;
    Counter& operator=(const Counter&) = delete;

    bool done() const { return m_value.load(std::memory_order_acquire) == 0; }

  private:
    friend struct Scheduler;
    std::atomic<int32_t> m_value { 0 };
    std::atomic<bool> m_failed { false };   // one of its jobs threw, or was left out: until it is flushed
    sync::Spinlock m_lock;
    Job* m_waiting = nullptr;
    Counter* const m_parent;
  };

  struct Job {
    static constexpr size_t kStorage = 128;
    alignas(16) std::byte storage[kStorage];
    void (*invoke)(void* storage, bool run) = nullptr;   // runs the function if asked to, and destroys it
    const char* name = nullptr;   // a literal: the numbers in the log are kept per pointer
    Counter* counter = nullptr;
    Job* next = nullptr;
    int64_t readyNs = 0;
    Priority priority = Priority::RenderPath;
    bool pooled = true;
    bool skip = false;            // what it waited for failed, so there is nothing whole for it to work on
  };

  // Threads start on the first call and end on the last stop. Without any, flush does all the work.
  void start(uint32_t workers);
  void stop();
  // How many threads a parallel loop may spread over, at most the workers and the one that flushes.
  void setWidth(uint32_t threads);
  uint32_t width();

  // The counter of the job that is running on this thread. Child jobs that count on it keep whoever waits
  // for the parent waiting for them too.
  Counter* current();

  // Works on the jobs counted here until none is left. False if one of them failed: what they made is not whole.
  bool flush(Counter& counter);

  // Logs what the workers did since the last call.
  void logStats(double seconds, uint32_t frames);

  // True if the scheduler does what this header says. Takes a few milliseconds.
  bool selfTest();

  Job* allocate();
  void submit(Job* job, Counter* wait);

  template<typename F>
  void run(const char* name, Priority priority, F&& function, Counter& counter, Counter* wait = nullptr) {
    using Function = std::decay_t<F>;
    static_assert(sizeof(Function) <= Job::kStorage && alignof(Function) <= 16, "Too much captured for one job: point to it.");
    Job* const job = allocate();
    new (job->storage) Function(std::forward<F>(function));
    job->invoke = [](void* storage, bool run) {
      Function& f = *std::launder(reinterpret_cast<Function*>(storage));
      struct Destroy { Function& f; ~Destroy() { f.~Function(); } } destroy { f };
      if (run)
        f();
    };
    job->name = name;
    job->priority = priority;
    job->counter = &counter;
    submit(job, wait);
  }

  // Calls function(i) for every i below count. Threads take the next grain items until none is left.
  template<typename F>
  void parallelFor(const char* name, Priority priority, uint32_t count, uint32_t grain, F&& function,
                   Counter& counter, Counter* wait = nullptr) {
    if (count == 0)
      return;
    struct Loop {
      std::atomic<uint32_t> next { 0 };
      std::decay_t<F> function;
      explicit Loop(F&& f) : function(std::forward<F>(f)) { }
    };
    // ponytail: one heap allocation per loop, a frame arena if loops ever become numerous
    const auto loop = std::make_shared<Loop>(std::forward<F>(function));
    grain = grain == 0 ? 1u : grain;
    const uint32_t pieces = (count - 1u) / grain + 1u;
    const uint32_t helpers = pieces < width() ? pieces : width();
    for (uint32_t h = 0; h < helpers; ++h) {
      run(name, priority, [loop, count, grain]() {
        for (uint32_t from; (from = loop->next.fetch_add(grain, std::memory_order_relaxed)) < count; ) {
          const uint32_t to = count - from < grain ? count : from + grain;
          for (uint32_t i = from; i < to; ++i)
            loop->function(i);
        }
      }, counter, wait);
    }
  }

  // Stages of jobs, built on the stack. Jobs of one stage run side by side, next() starts a stage that
  // waits for the one before. Leaving the scope flushes it.
  class Graph {
  public:
    explicit Graph(Priority priority) : m_priority(priority) { m_stages[0].emplace(&m_all); }
    ~Graph() { jobs::flush(m_all); }

    Graph& next() {
      if (!std::exchange(m_used, false))   // nothing to wait for in an empty stage, so keep the one before it
        return *this;
      if (++m_at == m_stages.size()) {
        jobs::flush(m_all);
        m_at = 0;
      }
      m_stages[m_at].emplace(&m_all);
      return *this;
    }
    template<typename F>
    Graph& run(const char* name, F&& function) {
      jobs::run(name, m_priority, std::forward<F>(function), *m_stages[m_at], wait());
      m_used = true;
      return *this;
    }
    template<typename F>
    Graph& parallelFor(const char* name, uint32_t count, uint32_t grain, F&& function) {
      jobs::parallelFor(name, m_priority, count, grain, std::forward<F>(function), *m_stages[m_at], wait());
      m_used |= count != 0;
      return *this;
    }

  private:
    Counter* wait() { return m_at != 0 ? &*m_stages[m_at - 1u] : nullptr; }

    Counter m_all;
    std::array<std::optional<Counter>, 8> m_stages;
    size_t m_at = 0;
    bool m_used = false;
    const Priority m_priority;
  };

}
