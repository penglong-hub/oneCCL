#pragma once
#include <chrono>
#include <fstream>
#include <mutex>
#include <atomic>
#include <stack>
#include <string>
#include <unistd.h>
#include <vector>
#include <unordered_set>
#include <thread>

namespace CTEvent {
using namespace std;
inline bool &enabled() {
    static bool _enabled = ((getenv("CTENABLE") != nullptr) && (string(getenv("CTENABLE")) == "1"));
    return _enabled;
}
struct Config {
    string tid = "tid";
    string pid = to_string(getpid());
    string logname = "ctevents.json";
    string args = "";
    bool operator==(const Config &rhs) {
        return logname == rhs.logname && tid == rhs.tid;
    }
};
inline Config config(Config config = {}) {
    static Config _config;
    if (!enabled())
        return _config;
    if (config == Config{})
        return _config;
    _config = config;
    return _config;
}
inline void setconfig(string uniquename) {
    if (!enabled())
        return;
    config({ uniquename, to_string(getpid()), uniquename + ".json", "" });
}
struct Event {
    string name;
    chrono::system_clock::time_point start;
    chrono::duration<double> dur;
    string tid;
    string pid;
    string args;
};

inline void flush();

struct CTEvent {
    CTEvent() {}
    static CTEvent &instance() {
        static CTEvent _queue{};
        return _queue;
    }
    ~CTEvent() {
        flush();
    }

    vector<Event> queue;
    mutex lock;
};
inline stack<Event> &tstack() {
    thread_local stack<Event> _tstack;
    return _tstack;
}
inline string &tid() {
    thread_local string _tid = "";
    if (_tid == "") {
        auto id = this_thread::get_id();
        stringstream ss;
        ss << id;
        _tid = ss.str();
    }
    return _tid;
}

inline void push(string name, string args, string tid, string pid) {
    if (!enabled())
        return;
    unique_lock<mutex> _(CTEvent::instance().lock);
    Event e{
        name, chrono::high_resolution_clock::now(), chrono::duration<double>(0), tid, pid, args
    };
    tstack().push(std::move(e));
};
inline void push(string name) {
    auto c = config();
    push(name, c.args, c.tid + "_" + tid(), c.pid);
}
inline void push(string name, string args) {
    auto c = config();
    push(name, args, c.tid + "_" + tid(), c.pid);
}
inline void push(string name, string args, string tid) {
    auto c = config();
    push(name, args, tid, c.pid);
}
inline void pop() {
    if (!enabled())
        return;
    if (tstack().empty())
        return;
    Event e = tstack().top();
    tstack().pop();
    e.dur = chrono::high_resolution_clock::now() - e.start;

    unique_lock<mutex> _(CTEvent::instance().lock);
    CTEvent::instance().queue.push_back(std::move(e));
}
inline void flush() {
    if (!enabled())
        return;
    unique_lock<mutex> _(CTEvent::instance().lock);
    if (CTEvent::instance().queue.empty())
        return;
    ofstream out(config().logname);
    out << "[\n";
    bool begin = true;
    for (auto &e : CTEvent::instance().queue) {
        string str = "";
        if (!begin)
            str += ",";
        else
            begin = false;
        str +=
            R"({"name":")" + e.name + R"(","ph":"X","pid":")" + e.pid + R"(","tid":")" + e.tid +
            R"(","ts":)" +
            to_string(
                chrono::duration_cast<chrono::microseconds>(e.start.time_since_epoch()).count()) +
            R"(,"dur":)" + to_string(chrono::duration_cast<chrono::microseconds>(e.dur).count());
        if (!e.args.empty()) {
            str += R"(,"args":)" + e.args;
        }
        str += "}\n";
        out << str;
    }
    out << "\n]\n";
    CTEvent::instance().queue.clear();
}
struct Scoped {
    Scoped(string name, string tid, string pid, string args) {
        push(name, tid, pid, args);
    }
    Scoped(string name) {
        push(name);
    }
    Scoped(string name, string args) {
        push(name, args);
    }
    ~Scoped() {
        pop();
    }
};

inline vector<double> get_stats(string name) {
    vector<Event> vec;
    std::copy_if(CTEvent::instance().queue.begin(),
                 CTEvent::instance().queue.end(),
                 std::back_inserter(vec),
                 [&](const Event &a) {
                     return a.name == name;
                 });
    if (vec.size() == 0)
        return {};

    auto max = *max_element(vec.begin(), vec.end(), [](const Event &a, const Event &b) {
        return a.dur < b.dur;
    });
    auto min = *max_element(vec.begin(), vec.end(), [](const Event &a, const Event &b) {
        return a.dur > b.dur;
    });
    double avg =
        std::accumulate(vec.begin(),
                        vec.end(),
                        0.0,
                        [](int sum, const Event &e) {
                            return sum + chrono::duration_cast<chrono::microseconds>(e.dur).count();
                        }) /
        vec.size();

    double accum = 0.0;
    std::for_each(vec.begin(), vec.end(), [&](const Event &e) {
        accum += (chrono::duration_cast<chrono::microseconds>(e.dur).count() - avg) *
                 (chrono::duration_cast<chrono::microseconds>(e.dur).count() - avg);
    });
    double stddev = std::sqrt(accum / (vec.size() - 1));

    return { (double)chrono::duration_cast<chrono::microseconds>(min.dur).count(),
             double(chrono::duration_cast<chrono::microseconds>(max.dur).count()),
             avg,
             stddev };
}

inline void print_stats(string total = "iteration") {
    unordered_set<string> names;
    for (auto &e : CTEvent::instance().queue) {
        names.insert(e.name);
    }
    string last = "";
    if (names.count(total) > 0)
        last = total;
    for (auto &n : names) {
        if (n != last) {
            auto r = get_stats(n);
            cout << n << ": " << r[0] << ", " << r[1] << ", " << r[2] << std::endl;
        }
    }
    if (last != "") {
        auto r = get_stats(last);
        cout << last << ": " << r[0] << ", " << r[1] << ", " << r[2] << std::endl;
    }
}
inline int forkcmd() {
    const int limit = 100;
    auto cmd = getenv("CTCMD");
    if (cmd == nullptr)
        return 0;
    char *args[limit] = {};
    args[0] = strtok(cmd, " ");
    int i = 0;
    while (args[i++] != NULL) {
        if (i == limit)
            return 0;
        args[i] = strtok(NULL, " ");
    }
    int pid = fork();
    if (pid == 0) {
        if ((execvp(args[0], args)) < 0) {
            cout << "error running ctcmd" << std::endl;
        }
        exit(0);
    }
    else
        return pid;
}
} // namespace CTEvent
