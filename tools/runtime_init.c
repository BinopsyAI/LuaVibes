/* PID 1 of the disposable LuaVibes test guest. No shell, mounts, network
 * setup or writable scratch area. No input controls a filename or argv. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <poll.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/reboot.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#define RESPONSE (256 * 1024)
#define BATCH 1024
#define DEADLINE_MS 2500

static void poweroff(void) {
    reboot(RB_POWER_OFF);
    reboot(RB_AUTOBOOT);
    _exit(1);
}

static int64_t now_ms(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) poweroff();
    return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void limit(int resource, unsigned long bytes) {
    struct rlimit r = {bytes, bytes};
    if (setrlimit(resource, &r)) _exit(120);
}

/* Only the static runtime, the driver and the pre-opened input and result
 * descriptors are available in the child. No socket, process creation,
 * device management, ptrace, module loading or writable filesystem. */
#define ALLOW(name) BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_##name, 0, 1), \
                    BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)
static void restrict_calls(void) {
    struct sock_filter ins[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        ALLOW(execve), ALLOW(exit), ALLOW(exit_group), ALLOW(arch_prctl),
        ALLOW(set_tid_address), ALLOW(set_robust_list), ALLOW(rseq),
        ALLOW(gettid), ALLOW(getpid), ALLOW(getuid), ALLOW(geteuid),
        ALLOW(getgid), ALLOW(getegid), ALLOW(getrandom), ALLOW(uname),
        ALLOW(read), ALLOW(readv), ALLOW(pread64), ALLOW(write), ALLOW(writev),
        ALLOW(open), ALLOW(openat), ALLOW(close), ALLOW(fstat), ALLOW(stat),
        ALLOW(newfstatat), ALLOW(lseek), ALLOW(fcntl), ALLOW(ioctl),
        ALLOW(readlink), ALLOW(readlinkat), ALLOW(access), ALLOW(getcwd),
        ALLOW(brk), ALLOW(mmap), ALLOW(mremap), ALLOW(munmap),
        ALLOW(madvise), ALLOW(mprotect), ALLOW(futex),
        ALLOW(sigaltstack), ALLOW(rt_sigaction), ALLOW(rt_sigprocmask),
        ALLOW(rt_sigreturn), ALLOW(gettimeofday), ALLOW(clock_gettime),
        ALLOW(clock_getres), ALLOW(time), ALLOW(getrlimit), ALLOW(prlimit64),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
    };
    struct sock_fprog program = {(unsigned short)(sizeof(ins) / sizeof(ins[0])), ins};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) ||
        prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program)) _exit(121);
}

static void worker(int in, int output, int jit) {
    int silent = open("/dev/null", O_WRONLY);
    if (silent < 0 || dup2(in, 0) < 0 || dup2(output, 1) < 0 || dup2(silent, 2) < 0)
        _exit(122);
    if (syscall(SYS_close_range, 3U, ~0U, 0)) _exit(123);
    limit(RLIMIT_AS, 64UL << 20);
    /* Let the normal SIGXCPU action distinguish CPU exhaustion from
     * unrelated kills. The hard limit and parent deadline still apply. */
    struct rlimit cpu = {1, 2};
    if (setrlimit(RLIMIT_CPU, &cpu)) _exit(120);
    limit(RLIMIT_FSIZE, 0);
    limit(RLIMIT_NOFILE, 12);
    limit(RLIMIT_CORE, 0);
    if (chroot("/sandbox") || chdir("/") || setgroups(0, NULL) ||
        setgid(65534) || setuid(65534) || getuid() == 0) _exit(124);
    limit(RLIMIT_NPROC, 1);
    char *const env[] = {"LC_ALL=C", "PATH=", NULL};
    char *const lua[] = {"/vm", "/driver.lua", NULL};
    char *const lj[] = {"/vm", "-joff", "/driver.lua", NULL};
    restrict_calls();
    execve("/vm", jit ? lj : lua, env);
    _exit(125);
}

static int send_all(int fd, const void *start, size_t n) {
    const char *p = start;
    while (n) {
        ssize_t written = write(fd, p, n);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return -1;
        n -= (size_t)written;
        p += written;
    }
    return 0;
}

static void one(int out, int in, int number, int jit) {
    int fd[2];
    if (pipe(fd)) poweroff();
    pid_t pid = fork();
    if (pid < 0) poweroff();
    if (!pid) worker(in, fd[1], jit);
    close(fd[1]);
    close(in);
    int64_t end = now_ms() + DEADLINE_MS;
    static unsigned char data[RESPONSE + 1];
    size_t used = 0;
    int status = 0, stop = 0;
    while (used < sizeof(data)) {
        int wait = (int)(end - now_ms());
        struct pollfd event = {fd[0], POLLIN | POLLHUP, 0};
        if (wait <= 0 || poll(&event, 1, wait) <= 0) { stop = 1; break; }
        ssize_t n = read(fd[0], data + used, sizeof(data) - used);
        if (n < 0) { stop = 1; break; }
        if (!n) break;
        used += (size_t)n;
    }
    if (used > RESPONSE) stop = 2;
    if (stop) kill(pid, SIGKILL);
    close(fd[0]);
    if (waitpid(pid, &status, 0) != pid) poweroff();
    int code = stop ? 300 + stop : WIFEXITED(status) ? WEXITSTATUS(status)
                                                    : 128 + WTERMSIG(status);
    if (code) used = 0;
    char header[64];
    int n = snprintf(header, sizeof(header), "LV7 %d %d %zu\n", number, code, used);
    if (send_all(out, header, (size_t)n) || send_all(out, data, used)) poweroff();
}

int main(void) {
    /* Never act as a normal userspace command, even if built on a host. */
    if (getpid() != 1 || getuid() != 0) return 126;
    int out = open("/dev/ttyS0", O_WRONLY | O_NOCTTY | O_CLOEXEC);
    struct termios t;
    if (out < 0 || tcgetattr(out, &t)) poweroff();
    cfmakeraw(&t);
    if (tcsetattr(out, TCSANOW, &t)) poweroff();
    if (send_all(out, "LV7 BEGIN\n", 10)) poweroff();
    int jit = access("/jit", F_OK) == 0;
    for (int i = 0; i < BATCH; i++) {
        char name[32];
        snprintf(name, sizeof(name), "/input/%d", i);
        int in = open(name, O_RDONLY | O_CLOEXEC);
        if (in < 0) break;
        one(out, in, i, jit);
    }
    if (send_all(out, "LV7 END\n", 8)) poweroff();
    tcdrain(out);
    close(out);
    poweroff();
    return 1;
}
