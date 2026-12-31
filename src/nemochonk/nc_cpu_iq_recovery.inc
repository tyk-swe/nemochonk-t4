// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// Bounded duplicate execution for single-user decode on preemptible CPUs.
// A stalled worker should not hold up a GPU graph that is waiting for the
// next MoE result. Workers share only immutable prepared weights. Each job
// writes into private storage and only the first finisher publishes its
// result. The caller combines the results in the original expert order.

class IqRecoveryPolicy {
    using Clock = std::chrono::steady_clock;
    Clock::time_point next_{};
    Clock::time_point hold_{};
    uint64_t total_ = 0;
    uint64_t stolen_ = 0;
    bool automatic_ = false;
    int limit_ = 0;

  public:
    explicit IqRecoveryPolicy(int available) {
        const char * setting = std::getenv("MAYA_NC_CPU_RECOVERY");
        if (!setting) {
            return;
        }
        automatic_ = std::strcmp(setting, "auto") == 0;
        const int wanted = automatic_ ? 24 : std::atoi(setting);
        if (wanted > 0) {
            limit_ = std::min({32, available, wanted});
        }
        if (automatic_) {
            (void)workers();
        }
    }

    int workers() {
        if (!automatic_) {
            return limit_;
        }
        const auto now = Clock::now();
        if (now >= next_) {
            next_ = now + std::chrono::milliseconds(500);
            if (FILE * f = std::fopen("/proc/stat", "r")) {
                unsigned long long a, b, c, d, e, f0, g, steal;
                if (std::fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &a, &b, &c, &d, &e, &f0, &g,
                                &steal) == 8) {
                    const uint64_t total = a + b + c + d + e + f0 + g + steal;
                    if (total_ && total > total_ && steal > stolen_ && (steal - stolen_) * 50 > total - total_) {
                        hold_ = now + std::chrono::seconds(30);
                    }
                    total_ = total;
                    stolen_ = steal;
                }
                std::fclose(f);
            }
        }
        return now < hold_ ? limit_ : 0;
    }
};

struct IqRecoveryPool {
    static constexpr int lanes = 32, max_u = 80, max_p = 80, band = 32;
    static constexpr int up_b = 16, dn_b = 768 / band;
    struct alignas(64) Step {
        std::atomic<int> cursor{0};
        alignas(64) std::atomic<int> done{0};
        std::atomic<unsigned char> flags[max_u * dn_b];
        void clear(int count) {
            cursor = 0;
            done = 0;
            for (int j = 0; j < count; j++) {
                flags[j].store(0, std::memory_order_relaxed);
            }
        }
    };
    struct Frame {
        int nuniq;
        const uint8_t *up[max_u], *dn[max_u];
        int order[max_u], off[max_u + 1], tok[max_p];
        size_t up_rb, dn_rb;
        uint32_t up_type, dn_type;
        Step step[2];
        alignas(64) uint8_t latent[8 * 3 * sizeof(IqQ8K)];
        alignas(64) uint8_t hidden[max_p * up_b * sizeof(IqQ8K)];
        alignas(64) float result[max_p * 768];
    };
    struct alignas(64) Guard {
        std::atomic<int> slot{-1};
    };
    Guard busy[lanes];
    std::unique_ptr<Frame> frames[lanes];
    int nt;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<uint64_t> epoch{0};
    uint64_t sequence = 0;
    std::atomic<bool> ending{false};
    std::atomic<int> asleep{0};
    std::mutex sleep_lock;
    std::condition_variable cv;
    explicit IqRecoveryPool(int n) : nt(std::max(1, std::min(n, lanes))) {
        const auto cpus = numa_physical_cpus().front();
        nt = std::min(nt, (int)cpus.size());
        try {
            for (int i = 1; i < nt; i++) {
                workers.emplace_back([this, i, cpus]() {
#if defined(__linux__)
                    if (!cpus.empty()) {
                        cpu_set_t set;
                        CPU_ZERO(&set);
                        CPU_SET(cpus[i % cpus.size()], &set);
                        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                    }
#endif
                    worker(i);
                });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(sleep_lock);
            ending.store(true);
        }
        cv.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
    ~IqRecoveryPool() { shutdown(); }
    static void compute(Frame & f, int id, bool down) {
        const auto & ops = get_iq_ops();
        const int bands = down ? dn_b : up_b;
        const int rows = down ? band : 256;
        const int u = f.order[id / bands];
        const int b = id % bands;
        const int p = f.off[u], count = f.off[u + 1] - p;
        alignas(64) float y[8][256];
        IqQ8K q[8];
        const uint8_t * xp[8] = {};
        float * yp[8] = {};
        for (int t = 0; t < count; t++) {
            xp[t] = down ? f.hidden + (p + t) * up_b * sizeof(IqQ8K)
                         : f.latent + f.tok[p + t] * 3 * sizeof(IqQ8K);
            yp[t] = y[t];
        }
        if (down) {
            prepared::dispatch(f.dn_type, f.dn[u], f.dn_rb, 4096, b * rows, (b + 1) * rows, xp, count, yp, true);
        } else {
            prepared::dispatch(f.up_type, f.up[u], f.up_rb, 768, b * rows, (b + 1) * rows, xp, count, yp, false);
            for (int t = 0; t < count; t++) {
                ops.act_relu2(y[t], 256);
                ops.quant_q8k(y[t], 0, 1, reinterpret_cast<uint8_t *>(&q[t]));
            }
        }
        Step & s = f.step[down];
        // 0 = original task, 1/2 = a backup was assigned. The value 3
        // reserves publication. Only the release increment below reports
        // completion, after the entire result has been copied.
        if (s.flags[id].exchange(3, std::memory_order_acq_rel) == 3) {
            return;
        }
        for (int t = 0; t < count; t++) {
            if (down) {
                std::memcpy(f.result + 768 * (p + t) + b * band, y[t], sizeof(float) * band);
            } else {
                std::memcpy(f.hidden + (up_b * (p + t) + b) * sizeof(IqQ8K), q + t, sizeof(IqQ8K));
            }
        }
        s.done.fetch_add(1, std::memory_order_acq_rel);
    }
    static void phase(Frame & f, bool down, int index) {
        Step & s = f.step[down];
        const int n = f.nuniq * (down ? dn_b : up_b);
        for (;;) {
            int id = s.cursor.fetch_add(1, std::memory_order_relaxed);
            if (id >= n) {
                break;
            }
            if (s.flags[id].load(std::memory_order_relaxed) != 3) {
                compute(f, id, down);
            }
        }
        // Rescue outstanding bands at the tail of the queue. Multiple
        // helpers may compute the same band, but never share a work buffer.
        for (unsigned char k = 0; k < 2 && s.done.load(std::memory_order_acquire) < n; k++) {
            int id = index * n / lanes;
            for (int i = 0; i < n; i++) {
                if ((i & 15) == 0 && s.done.load(std::memory_order_acquire) >= n) {
                    return;
                }
                if (id >= n) {
                    id = 0;
                }
                unsigned char status = k;
                if (s.flags[id].load(std::memory_order_relaxed) == status &&
                    s.flags[id].compare_exchange_strong(status, k + 1, std::memory_order_relaxed)) {
                    compute(f, id, down);
                }
                id++;
            }
        }
        while (s.done.load(std::memory_order_acquire) < n) {
            cpu_relax_iq();
        }
    }
    void worker(int i) {
        uint64_t seen = 0;
        unsigned spin = 0;
        auto t = std::chrono::steady_clock::now();
        while (!ending.load(std::memory_order_relaxed)) {
            const uint64_t g = epoch.load(std::memory_order_acquire);
            if (g != 0 && g != seen) {
                const int slot = g & 63u;
                // Publish a hazard pointer before dereferencing frames.
                // The sequentially consistent generation check pairs with
                // retirement and the caller's slot scan. Work from a prior
                // generation cannot get access to a reused frame.
                busy[i].slot.store(slot);
                if (epoch.load() == g) {
                    Frame & f = *frames[slot];
                    phase(f, false, i);
                    phase(f, true, i);
                }
                busy[i].slot.store(-1);
                seen = g;
                spin = 0;
                t = std::chrono::steady_clock::now();
            } else {
                cpu_relax_iq();
                if (((++spin) & 2047) == 0 && std::chrono::steady_clock::now() - t > std::chrono::milliseconds(3)) {
                    std::unique_lock<std::mutex> lock(sleep_lock);
                    asleep.fetch_add(1);
                    cv.wait(lock, [&] {
                        const auto x = epoch.load();
                        return ending.load() || (x && x != seen);
                    });
                    asleep.fetch_sub(1);
                }
            }
        }
    }
    void run(int n, const uint8_t * const * up, const uint8_t * const * dn, int t, const int * off, const int * tokens,
             const float * weights, const float * lat, float * out, uint32_t ut, uint32_t dt, size_t ur, size_t dr) {
        const auto & ops = get_iq_ops();
        // A preempted worker can still be reading the previous frame.
        // Each worker pins at most one; the caller can always get a slot.
        uint64_t taken = 0;
        for (int i = 1; i < nt; i++) {
            const int k = busy[i].slot.load();
            if (k >= 0) {
                taken |= 1ull << k;
            }
        }
        int slot = 0;
        while (taken & (1ull << slot)) {
            slot++;
        }
        if (!frames[slot]) {
            frames[slot].reset(new Frame);
        }
        Frame & f = *frames[slot];
        f.up_type = ut;
        f.dn_type = dt;
        f.up_rb = ur;
        f.dn_rb = dr;
        f.nuniq = n;
        std::copy(up, up + n, f.up);
        std::copy(dn, dn + n, f.dn);
        std::copy(off, off + n + 1, f.off);
        std::copy(tokens, tokens + off[n], f.tok);
        for (int i = 0; i < n; i++) {
            f.order[i] = i;
        }
        if (t > 1) {
            std::sort(f.order, f.order + n, [&](int i, int j) {
                int a = off[i + 1] - off[i], b = off[j + 1] - off[j];
                return a > b || (a == b && i < j);
            });
        }
        for (int i = 0; i < t; i++) {
            ops.quant_q8k(lat + i * 768, 0, 3, f.latent + 3 * i * sizeof(IqQ8K));
        }
        f.step[0].clear(n * up_b);
        f.step[1].clear(n * dn_b);
        epoch.store((++sequence << 6) | slot);
        if (asleep.load()) {
            std::lock_guard<std::mutex> lock(sleep_lock);
            cv.notify_all();
        }
        phase(f, false, 0);
        phase(f, true, 0);
        epoch.store(0); // retire, all output bands have been published
        for (int i = 0; i < off[n]; i++) {
            ops.axpy(out + tokens[i] * 768, f.result + i * 768, weights[i], 768);
        }
    }
};
