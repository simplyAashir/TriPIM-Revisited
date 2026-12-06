// =============================================================================
// common.h  -  small shared helpers: types, timer, memory usage, CSV output,
//              command-line parsing.
// Project : TriPIM Revisited - exact partitioned triangle counting
// Authors : Muhammad Aashir Sheraz, Muhammad Yasir Suhail
// =============================================================================
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <sys/resource.h>

// Vertex id: 32 bit is enough for every graph that fits in 4 GB of WSL RAM.
using vid_t = uint32_t;
// Edge offsets and triangle counts are ALWAYS 64 bit (fix for weakness W4c).
using eid_t = uint64_t;
using count_t = uint64_t;

// ---------------------------------------------------------------- timing ---
struct Timer {
    std::chrono::steady_clock::time_point t0;
    Timer() { reset(); }
    void reset() { t0 = std::chrono::steady_clock::now(); }
    double sec() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

// Peak resident memory of THIS process in MB (Linux reports KB).
inline double peak_rss_mb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1024.0;
}

// ------------------------------------------------------- command line -------
// Very small "--key value" / "--flag" parser so that every binary is
// configured the same way and every option is printed in the CSV.
struct Args {
    std::map<std::string, std::string> kv;
    Args(int argc, char **argv) {
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            if (a.rfind("--", 0) != 0) continue;
            a = a.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                kv[a] = argv[i + 1];
                i++;
            } else {
                kv[a] = "1";
            }
        }
    }
    bool has(const std::string &k) const { return kv.count(k) > 0; }
    std::string str(const std::string &k, const std::string &d = "") const {
        auto it = kv.find(k);
        return it == kv.end() ? d : it->second;
    }
    long num(const std::string &k, long d) const {
        auto it = kv.find(k);
        return it == kv.end() ? d : std::atol(it->second.c_str());
    }
    double real(const std::string &k, double d) const {
        auto it = kv.find(k);
        return it == kv.end() ? d : std::atof(it->second.c_str());
    }
};

// ------------------------------------------------------------- CSV row ------
// One result = one CSV row. Columns are written as key=value pairs to stdout
// ("RESULT,key=value,...") and the Python scripts turn them into tables.
struct Row {
    std::vector<std::pair<std::string, std::string>> cols;
    template <class T> Row &add(const std::string &k, T v) {
        cols.push_back({k, std::to_string(v)});
        return *this;
    }
    Row &add(const std::string &k, const std::string &v) {
        cols.push_back({k, v});
        return *this;
    }
    Row &add(const std::string &k, const char *v) { return add(k, std::string(v)); }
    void print(FILE *f = stdout) const {
        std::fprintf(f, "RESULT");
        for (auto &c : cols) std::fprintf(f, ",%s=%s", c.first.c_str(), c.second.c_str());
        std::fprintf(f, "\n");
        std::fflush(f);
    }
};

inline void die(const std::string &msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::exit(1);
}
