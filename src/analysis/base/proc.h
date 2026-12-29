// Child programs, as Python's subprocess runs them: spawned with pipes to their stdin / stdout and their stderr to a
// file (or into stdout), the signals restored to their defaults in the child, and a Ctrl-C of ours that stops a wait
// or a read (Interrupted) instead of killing this program, so a stack run can log it and keep its finished slices.
#pragma once
#include <csignal>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include "../../posix_compat.h"
#include <vector>

namespace lamina {

// Set by SIGINT once install_interrupt_flag() ran; a blocked read, write or wait then throws Interrupted.
extern volatile std::sig_atomic_t g_interrupted;
struct Interrupted : std::runtime_error {
    Interrupted() : std::runtime_error("interrupted") {}
};
void install_interrupt_flag();
// Ignore SIGPIPE in this program (a closed pipe is then an error of the write, as in Python).
void ignore_sigpipe();

struct ChildSpec {
    std::vector<std::string> argv;
    const std::vector<std::string>* env = nullptr;   // 'NAME=value' entries; nullptr: this program's environment
    bool search_path = false;                         // argv[0] looked up in $PATH
    bool pipe_stdin = false, pipe_stdout = false;
    bool pipe_stderr = false;                         // stderr into a pipe of its own (err_fd())
    int stderr_fd = -1;                               // a file descriptor for the child's stderr (-1: ours)
    bool stderr_to_stdout = false;                    // stderr into the stdout pipe
    bool stdout_devnull = false, stderr_devnull = false;
};

class Child {
public:
    Child() = default;
    explicit Child(const ChildSpec& spec);            // throws std::runtime_error when it cannot start
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;
    Child(Child&& o) noexcept;
    Child& operator=(Child&& o) noexcept;
    ~Child();

    pid_t pid() const { return pid_; }
    int in_fd() const { return in_; }
    int out_fd() const { return out_; }
    int err_fd() const { return err_; }
    void close_in();
    void close_out();
    void close_err();
    // Python's returncode: the exit status, or minus the signal that ended it; nullopt while it runs.
    std::optional<int> poll();
    int wait();                                       // throws Interrupted on a Ctrl-C of ours
    std::optional<int> wait_for(double seconds);      // nullopt when it still runs after 'seconds'
    void signal(int sig);
    bool running() { return !poll().has_value(); }

    // Read exactly n bytes from the stdout pipe; false at the end of the output before n (got set to what came).
    bool read_exact(void* buf, size_t n, size_t* got = nullptr);
    // Write all of it to the stdin pipe; false when the child no longer reads it.
    bool write_all(const void* buf, size_t n);
    // The next line of the stdout pipe, Python's universal newlines ('\r\n' and '\r' end a line as '\n'); false at
    // the end of the output.
    bool read_line(std::string& line);

private:
    pid_t pid_ = -1;
    int in_ = -1, out_ = -1, err_ = -1;
    std::optional<int> rc_;
    std::string buf_;
    size_t pos_ = 0;
    bool eof_ = false, pending_cr_ = false;
};

// The full path of a program in $PATH ('' when none), and of this program itself.
std::string which(const std::string& name);
std::string self_exe_path();
// This program is the one inside Lamina's AppImage, whose folder is gone once the app closes (APPIMAGE alone does not say so:
// every program started from another AppImage, a terminal or an editor, has it too)
bool in_appimage();
// stdout of a short command (stderr dropped); nullopt when it cannot run, fails or takes longer than 'timeout' s.
// any_exit: its stdout whatever its exit status (Python's subprocess.run(...).stdout).
std::optional<std::string> run_capture(const std::vector<std::string>& argv, double timeout, bool any_exit = false);

}  // namespace lamina
