// Optional Windows I/O worker for MAGI-2 T8. One consumer owns the file
// handle, its manual-reset events and an aligned destination until return.
// ReadFile is used only on a read-only overlapped handle opened by Python.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <algorithm>
#include <limits>

namespace {
constexpr unsigned max_queue = 32;
constexpr std::uint64_t page = 4096;
struct Window {
    std::uint64_t dst, bytes, pos;
};
static_assert(sizeof(Window) == 24);
struct Slot {
    OVERLAPPED io{};
    DWORD requested{};
};

DWORD await_read(HANDLE file, Slot& slot) noexcept {
    DWORD n = 0;
    if (!GetOverlappedResult(file, &slot.io, &n, TRUE)) {
        const auto err = GetLastError();
        return err ? err : ERROR_READ_FAULT;
    }
    return n == slot.requested ? ERROR_SUCCESS : ERROR_HANDLE_EOF;
}
}

// Return a Win32 error code, never a partially successful byte count.
// The caller may fall back to its buffered path on any nonzero result.
extern "C" __declspec(dllexport) DWORD t8_read_windows_v1(
    HANDLE file, unsigned char* buffer, std::uint64_t capacity,
    const Window* windows, unsigned count, unsigned chunk,
    const HANDLE* events, unsigned depth) noexcept {
    if (!file || file == INVALID_HANDLE_VALUE || !buffer || !capacity ||
        (reinterpret_cast<uintptr_t>(buffer) & (page-1)) ||
        !windows || count > 65536 || !events || depth < 1 || depth > max_queue ||
        chunk < page || chunk > 32u*1024*1024 || chunk % page) {
        return ERROR_INVALID_PARAMETER;
    }
    std::uint64_t previous = 0;
    for (unsigned i=0; i<count; ++i) {
        const auto w = windows[i];
        if (w.dst < previous || !w.bytes || (w.dst | w.bytes | w.pos) % page ||
            w.dst > capacity || w.bytes > capacity-w.dst ||
            w.pos > INT64_MAX || w.bytes > INT64_MAX-w.pos) {
            return ERROR_INVALID_PARAMETER;
        }
        previous = w.dst + w.bytes;
    }
    for (unsigned i=0; i<depth; ++i) {
        if (!events[i] || events[i]==INVALID_HANDLE_VALUE) return ERROR_INVALID_HANDLE;
    }

    Slot queue[max_queue]{};
    unsigned head=0, pending=0;
    auto consume = [&]() {
        const DWORD err=await_read(file,queue[head]);
        head = (head+1)%depth;
        --pending;
        return err;
    };
    auto drain = [&](DWORD err) {
        for (unsigned i=0; i<pending; ++i) {
            CancelIoEx(file,&queue[(head+i)%depth].io);
        }
        while (pending) consume();
        return err ? err : static_cast<DWORD>(ERROR_READ_FAULT);
    };

    for (unsigned i=0; i<count; ++i) {
        const Window w = windows[i];
        for (std::uint64_t offset=0; offset<w.bytes; ) {
            if (pending == depth) {
                const DWORD err = consume();
                if (err) return drain(err);
            }
            const unsigned tail = (head+pending)%depth;
            Slot& task = queue[tail];
            const auto pos = w.pos+offset;
            task.io = {};
            task.io.Offset = static_cast<DWORD>(pos);
            task.io.OffsetHigh = static_cast<DWORD>(pos>>32);
            task.io.hEvent = events[tail];
            task.requested = static_cast<DWORD>(std::min<std::uint64_t>(chunk,w.bytes-offset));
            if (!ReadFile(file,buffer+w.dst+offset,task.requested,nullptr,&task.io)) {
                const DWORD err=GetLastError();
                if (err != ERROR_IO_PENDING) return drain(err);
            }
            ++pending;
            offset += task.requested;
        }
    }
    while (pending) {
        const DWORD err=consume();
        if (err) return drain(err);
    }
    return ERROR_SUCCESS;
}
