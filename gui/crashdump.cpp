#include "crashdump.h"

#include <windows.h>
#include <dbghelp.h>

#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>

#include <QDir>
#include <QFile>
#include <QFileInfo>

#include "diaglog.h"
#include "version.h"

namespace {

// Everything the handler needs is set up at install(): when it runs, the heap may be the thing that broke.
wchar_t g_dmp[600], g_txt[600];
LONG g_busy = 0;
LONG g_owner = 0;        // who writes the record: 0 nobody yet, 1 the writing thread, 2 the thread that failed
HANDLE g_started = nullptr;
BOOLEAN (NTAPI* g_shuttingDown)() = nullptr;   // ntdll's RtlDllShutdownInProgress
DWORD g_main = 0;
char g_what[300];   // the text of a C++ exception, when one is at fault
char g_build[80];   // which build this is: the exe's link time and the id of its .pdb (tools/crash_lines.py checks it)

const DWORD kTerminate = 0xE0584C01, kInvalidParameter = 0xE0584C02, kPureCall = 0xE0584C03, kAbort = 0xE0584C04;
const DWORD kCpp = 0xE06D7363;

const char* nameOf(DWORD code) {
    switch (code) {
    case EXCEPTION_ACCESS_VIOLATION: return "access violation";
    case EXCEPTION_STACK_OVERFLOW: return "stack overflow";
    case EXCEPTION_INT_DIVIDE_BY_ZERO: return "integer division by zero";
    case EXCEPTION_ILLEGAL_INSTRUCTION: return "illegal instruction";
    case EXCEPTION_IN_PAGE_ERROR: return "a page of memory or of a file could not be read";
    case EXCEPTION_ARRAY_BOUNDS_EXCEEDED: return "array bounds exceeded";
    case kCpp: return "a C++ exception that nothing caught";
    case kTerminate: return "terminate";
    case kInvalidParameter: return "an invalid parameter in a C runtime call";
    case kPureCall: return "a pure virtual call";
    case kAbort: return "abort";
    }
    return "exception";
}

// "xLamina.exe+0x1a2b3c": the module's file name alone (its folder can hold the user's name) and the offset in it
void place(DWORD64 addr, char* out, size_t cap) {
    HMODULE h = nullptr;
    wchar_t path[MAX_PATH];
    if (addr && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)addr, &h) && h) {
        const DWORD len = GetModuleFileNameW(h, path, MAX_PATH);
        if (len > 0 && len < MAX_PATH) {
            const wchar_t* base = path;
            for (const wchar_t* p = path; *p; ++p) if (*p == L'\\' || *p == L'/') base = p + 1;
            char name[80] = {0};
            WideCharToMultiByte(CP_UTF8, 0, base, -1, name, sizeof name - 1, nullptr, nullptr);
            _snprintf_s(out, cap, _TRUNCATE, "%s+0x%llx", name, (unsigned long long)(addr - (DWORD64)h));
            return;
        }
    }
    _snprintf_s(out, cap, _TRUNCATE, "0x%llx", (unsigned long long)addr);
}

// the return addresses up the stack, by the unwind tables every x64 module carries (no symbols, no allocation)
int walk(const CONTEXT* start, DWORD64* pcs, int cap) {
    CONTEXT c = *start;
    int n = 0;
    __try {
        if (!c.Rip) {   // a call through an empty pointer: the caller's address is on top of the stack
            c.Rip = *(DWORD64*)c.Rsp;
            c.Rsp += 8;
        }
        while (n < cap && c.Rip) {
            pcs[n++] = c.Rip;
            DWORD64 base = 0;
            PRUNTIME_FUNCTION f = RtlLookupFunctionEntry(c.Rip, &base, nullptr);
            if (!f) {   // a leaf function: the return address is on top of the stack
                c.Rip = *(DWORD64*)c.Rsp;
                c.Rsp += 8;
            } else {
                void* handler = nullptr;
                DWORD64 frame = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, c.Rip, f, &c, &handler, &frame, nullptr);
            }
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return n;
}

// The what() of a thrown C++ object that derives from std::exception, read from the exception record as the
// compiler lays it out (x64: the offsets are relative to the throwing module).
struct ThrowInfoRva { unsigned attributes; int unwind, forwardCompat, catchableTypeArray; };
struct CatchableTypesRva { int n; int types[1]; };
struct CatchableTypeRva { unsigned properties; int type; int mdisp, pdisp, vdisp; int size; int copy; };
struct TypeDescriptorRaw { void* vfptr; void* spare; char name[1]; };

void whatOf(const EXCEPTION_RECORD* r) {
    __try {
        if (r->ExceptionCode != kCpp || r->NumberParameters < 4) return;
        const char* object = (const char*)r->ExceptionInformation[1];
        const char* image = (const char*)r->ExceptionInformation[3];
        const ThrowInfoRva* ti = (const ThrowInfoRva*)r->ExceptionInformation[2];
        if (!object || !ti || !image) return;
        const CatchableTypesRva* arr = (const CatchableTypesRva*)(image + ti->catchableTypeArray);
        for (int i = 0; i < arr->n && i < 32; ++i) {
            const CatchableTypeRva* ct = (const CatchableTypeRva*)(image + arr->types[i]);
            const TypeDescriptorRaw* td = (const TypeDescriptorRaw*)(image + ct->type);
            if (i == 0) strncpy_s(g_what, td->name, _TRUNCATE);   // at least the type's (decorated) name
            if (strcmp(td->name, ".?AVexception@std@@") == 0 && ct->pdisp == -1) {
                const std::exception* e = (const std::exception*)(object + ct->mdisp);
                strncpy_s(g_what, e->what(), _TRUNCATE);
                return;
            }
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
}

struct Job { EXCEPTION_POINTERS* ep; DWORD thread; };

// the text record: the error, the build, the stack as module + offset lines
void writeText(const Job* j) {
    const EXCEPTION_RECORD* r = j->ep->ExceptionRecord;
    static char text[8192];
    int n = 0;
    auto add = [&](const char* fmt, ...) {
        if (n >= (int)sizeof text - 1) return;
        va_list ap;
        va_start(ap, fmt);
        const int k = _vsnprintf_s(text + n, sizeof text - n, _TRUNCATE, fmt, ap);
        va_end(ap);
        n = k < 0 ? (int)sizeof text - 1 : n + k;
    };
    SYSTEMTIME st;
    GetLocalTime(&st);
    char where[160];
    place((DWORD64)r->ExceptionAddress, where, sizeof where);
    add("xLamina %s closed on an error, %04d-%02d-%02d %02d:%02d:%02d\n", XLAMINA_VERSION, st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
    if (g_build[0]) add("build: %s\n", g_build);
    add("error: %s (code 0x%08lX) at %s\n", nameOf(r->ExceptionCode), r->ExceptionCode, where);
    if ((r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION || r->ExceptionCode == EXCEPTION_IN_PAGE_ERROR) && r->NumberParameters >= 2)
        add("it %s address 0x%llx\n", r->ExceptionInformation[0] == 1 ? "wrote to" : r->ExceptionInformation[0] == 8 ? "ran code at" : "read", (unsigned long long)r->ExceptionInformation[1]);
    whatOf(r);
    if (g_what[0]) add("text: %s\n", g_what);
    add("thread: %lu%s\n", j->thread, j->thread == g_main ? " (the window's)" : " (a worker)");
    DWORD64 pcs[48];
    const int depth = walk(j->ep->ContextRecord, pcs, 48);
    add("stack:\n");
    for (int i = 0; i < depth; ++i) {
        place(pcs[i], where, sizeof where);
        add("  %s\n", where);
    }
    HANDLE f = CreateFileW(g_txt, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        DWORD done = 0;
        WriteFile(f, text, (DWORD)n, &done, nullptr);
        FlushFileBuffers(f);
        CloseHandle(f);
    }
}
void writeTextGuarded(const Job* j) {
    __try { writeText(j); } __except (EXCEPTION_EXECUTE_HANDLER) {}
}

// On a thread of its own: the one that failed may have no stack left.
DWORD WINAPI writer(LPVOID param) {
    const Job* j = (const Job*)param;
    if (InterlockedCompareExchange(&g_owner, 1, 0) != 0) return 0;   // the failing thread gave up waiting and wrote the text
    if (g_started) SetEvent(g_started);
    writeText(j);
    HANDLE f = CreateFileW(g_dmp, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        MINIDUMP_EXCEPTION_INFORMATION mei{j->thread, j->ep, FALSE};
        MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f,
                          (MINIDUMP_TYPE)(MiniDumpNormal | MiniDumpWithThreadInfo | MiniDumpWithUnloadedModules | MiniDumpWithIndirectlyReferencedMemory), &mei, nullptr, nullptr);
        CloseHandle(f);
    }
    return 0;
}

// The error is written down, then goes on to Windows as it did before (which ends the program and records it in
// its own event log).
LONG WINAPI filter(EXCEPTION_POINTERS* ep) {
    if (InterlockedExchange(&g_busy, 1) != 0) {
        // another thread failed first and is being written down: returning now would let Windows end the program
        // in the middle of that
        Sleep(25000);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    Job j{ep, GetCurrentThreadId()};
    auto here = [&] { if (InterlockedCompareExchange(&g_owner, 2, 0) == 0) writeTextGuarded(&j); };
    // While Windows unloads the program's DLLs no new thread can start: the text is written here, without the dump.
    if (g_shuttingDown && g_shuttingDown()) { here(); return EXCEPTION_CONTINUE_SEARCH; }
    HANDLE t = CreateThread(nullptr, 0, writer, &j, 0, nullptr);
    if (!t) { here(); return EXCEPTION_CONTINUE_SEARCH; }
    // a thread that does not start within three seconds is held up by the very thing that failed (a fault inside a
    // DLL's own start or end code keeps the loader's lock): the text at least, from here
    if (!g_started || WaitForSingleObject(g_started, 3000) == WAIT_OBJECT_0) WaitForSingleObject(t, 20000);
    else {
        here();
        if (g_owner == 1) WaitForSingleObject(t, 20000);   // it started in that very moment
    }
    CloseHandle(t);
    return EXCEPTION_CONTINUE_SEARCH;
}

// "6b1c5f7d 0123...-1": the exe's link time, and the id and age of the .pdb the linker wrote with it
void readBuildId() {
    __try {
        const BYTE* base = (const BYTE*)GetModuleHandleW(nullptr);
        const IMAGE_NT_HEADERS* nt = (const IMAGE_NT_HEADERS*)(base + ((const IMAGE_DOS_HEADER*)base)->e_lfanew);
        char pdb[48] = "";
        const IMAGE_DATA_DIRECTORY& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DEBUG];
        for (DWORD i = 0; i + sizeof(IMAGE_DEBUG_DIRECTORY) <= dd.Size; i += sizeof(IMAGE_DEBUG_DIRECTORY)) {
            const IMAGE_DEBUG_DIRECTORY* d = (const IMAGE_DEBUG_DIRECTORY*)(base + dd.VirtualAddress + i);
            if (d->Type != IMAGE_DEBUG_TYPE_CODEVIEW || d->SizeOfData < 24 || !d->AddressOfRawData) continue;
            const BYTE* cv = base + d->AddressOfRawData;
            if (memcmp(cv, "RSDS", 4) != 0) continue;
            GUID g;
            DWORD age;
            memcpy(&g, cv + 4, sizeof g);
            memcpy(&age, cv + 20, sizeof age);
            _snprintf_s(pdb, sizeof pdb, _TRUNCATE, " %08lX%04X%04X%02X%02X%02X%02X%02X%02X%02X%02X-%lx", g.Data1, g.Data2, g.Data3, g.Data4[0], g.Data4[1],
                        g.Data4[2], g.Data4[3], g.Data4[4], g.Data4[5], g.Data4[6], g.Data4[7], age);
            break;
        }
        _snprintf_s(g_build, sizeof g_build, _TRUNCATE, "%08lx%s", nt->FileHeader.TimeDateStamp, pdb);
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
}

// The ends that are not exceptions (terminate, abort, the C runtime's own checks) are made into one, so that the
// same handler sees them with the stack they happened on.
void noteCurrentException() {
    if (g_what[0]) return;
    try {
        if (std::exception_ptr e = std::current_exception()) std::rethrow_exception(e);
    } catch (const std::exception& e) {
        strncpy_s(g_what, e.what(), _TRUNCATE);
    } catch (...) {
        strncpy_s(g_what, "an exception that is not a std::exception", _TRUNCATE);
    }
}
[[noreturn]] void endWith(DWORD code) {
    RaiseException(code, EXCEPTION_NONCONTINUABLE, 0, nullptr);
    TerminateProcess(GetCurrentProcess(), code);
    for (;;) {}
}
void onTerminate() { noteCurrentException(); endWith(kTerminate); }
void onAbort(int) { noteCurrentException(); endWith(kAbort); }
void onPureCall() { endWith(kPureCall); }
void onInvalidParameter(const wchar_t*, const wchar_t*, const wchar_t*, unsigned, uintptr_t) { endWith(kInvalidParameter); }

}  // namespace

namespace CrashDump {

void install(const QString& dir) {
    if (dir.isEmpty() || g_dmp[0]) return;
    QDir().mkpath(dir);
    // the newest three dumps stay (this session's would be the fourth)
    const QFileInfoList old = QDir(dir).entryInfoList({"crash-*.dmp"}, QDir::Files, QDir::Name | QDir::Reversed);
    for (int i = 2; i < old.size(); ++i) QFile::remove(old[i].absoluteFilePath());
    SYSTEMTIME st;
    GetLocalTime(&st);
    const QString dmp = QDir::toNativeSeparators(QDir(dir).filePath(QString::asprintf("crash-%04d%02d%02d-%02d%02d%02d.dmp", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond)));
    const QString txt = QDir::toNativeSeparators(QDir(dir).filePath("last-crash.txt"));
    if (dmp.size() >= 590 || txt.size() >= 590) return;
    dmp.toWCharArray(g_dmp);
    txt.toWCharArray(g_txt);
    g_main = GetCurrentThreadId();
    g_started = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (HMODULE nt = GetModuleHandleW(L"ntdll.dll")) g_shuttingDown = (BOOLEAN (NTAPI*)())GetProcAddress(nt, "RtlDllShutdownInProgress");
    readBuildId();
    SetUnhandledExceptionFilter(filter);
    std::set_terminate(onTerminate);   // (per thread in this runtime: a worker's terminate arrives through abort)
    signal(SIGABRT, onAbort);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _set_purecall_handler(onPureCall);
    _set_invalid_parameter_handler(onInvalidParameter);
    ULONG guarantee = 64 * 1024;   // room to start the writing thread from after a stack overflow on the window's thread
    SetThreadStackGuarantee(&guarantee);
}

// An exception's text can name a file: the log's own rule takes the user's folder and every other folder out of it
// (the module lines hold file names only).
static QString readLast(bool remove) {
    if (!g_txt[0]) return {};
    QFile f(QString::fromWCharArray(g_txt));
    if (!f.open(QIODevice::ReadOnly)) return {};
    const QString text = QString::fromUtf8(f.read(16384)).trimmed();
    f.close();
    if (remove) f.remove();
    return DiagLog::redact(text);
}
QString takeLast() { return readLast(true); }
QString peekLast() { return readLast(false); }

#ifdef XLAMINA_TEST_HOOKS
namespace {
struct Base {
    Base() { call(); }
    virtual ~Base() {}
    virtual void pure() = 0;
    void call() { pure(); }
};
struct Derived : Base { void pure() override {} };
#pragma warning(push)
#pragma warning(disable : 4717)   // (the recursion is the test)
int deeper(volatile int n) { volatile char pad[4096]; pad[0] = (char)n; return deeper(n + 1) + pad[0]; }
#pragma warning(pop)
// (without Control Flow Guard's check on this one call: with it Windows ends the program at the check, past every
// handler, as it does for a call in code built without the guard, which is the case the record has to cover)
__declspec(guard(nocf)) void callNothing() { void (*volatile nothing)() = nullptr; nothing(); }
void thrower() noexcept { throw std::runtime_error("a test exception out of a noexcept function"); }
}  // namespace

void test(const QString& kind) {
    if (kind == "null") { volatile int* p = nullptr; *p = 1; }
    else if (kind == "throw") std::thread([] { throw std::runtime_error("a test exception, C:\\Users\\Someone\\Pictures\\stack one\\IMG_0001.tif could not be read"); }).join();
    else if (kind == "noexcept") std::thread([] { thrower(); }).join();
    else if (kind == "abort") abort();
    else if (kind == "purecall") { Derived d; }
    else if (kind == "stack") deeper(0);
    else if (kind == "call") callNothing();
    else if (kind == "two") {   // two threads fail a moment apart: the record of the first must still be whole
        std::thread a([] { volatile int* p = nullptr; *p = 1; }), b([] { Sleep(30); volatile int* p = nullptr; *p = 2; });
        a.join();
        b.join();
    }
}
#endif

}  // namespace CrashDump
