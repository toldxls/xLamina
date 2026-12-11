"""The lines of a crash record, as function and source line.

    python tools\\crash_lines.py FILE SYMBOLS

FILE is a session log from a problem report (or last-crash.txt, or the lines pasted into a text file): every
"xLamina.exe+0x1a2b3c" in it is looked up. SYMBOLS is the folder that holds the .pdb files of the same release
(dist\\xLamina-<version>-win64-symbols, which tools\\package.cmd makes beside the zip; for a development build,
build\\gui). Windows only: it asks dbghelp.dll, which every Windows has.
"""
import ctypes
import os
import re
import sys
from ctypes import wintypes


class SymbolInfo(ctypes.Structure):
    _fields_ = [("SizeOfStruct", wintypes.ULONG), ("TypeIndex", wintypes.ULONG), ("Reserved", ctypes.c_uint64 * 2),
                ("Index", wintypes.ULONG), ("Size", wintypes.ULONG), ("ModBase", ctypes.c_uint64), ("Flags", wintypes.ULONG),
                ("Value", ctypes.c_uint64), ("Address", ctypes.c_uint64), ("Register", wintypes.ULONG), ("Scope", wintypes.ULONG),
                ("Tag", wintypes.ULONG), ("NameLen", wintypes.ULONG), ("MaxNameLen", wintypes.ULONG), ("Name", ctypes.c_char * 1024)]


class Line64(ctypes.Structure):
    _fields_ = [("SizeOfStruct", wintypes.DWORD), ("Key", ctypes.c_void_p), ("LineNumber", wintypes.DWORD),
                ("FileName", ctypes.c_char_p), ("Address", ctypes.c_uint64)]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    folder = os.path.abspath(sys.argv[2])
    dbghelp = ctypes.WinDLL("dbghelp.dll")
    dbghelp.SymLoadModuleEx.restype = ctypes.c_uint64
    dbghelp.SymLoadModuleEx.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, wintypes.DWORD,
                                        ctypes.c_void_p, wintypes.DWORD]
    dbghelp.SymFromAddr.argtypes = [wintypes.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(SymbolInfo)]
    dbghelp.SymGetLineFromAddr64.argtypes = [wintypes.HANDLE, ctypes.c_uint64, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(Line64)]
    dbghelp.SymInitialize.argtypes = [wintypes.HANDLE, ctypes.c_char_p, wintypes.BOOL]
    process = wintypes.HANDLE(0x584C)   # any number: nothing is attached to
    dbghelp.SymSetOptions(0x10 | 0x2)   # load lines, undecorate names
    if not dbghelp.SymInitialize(process, None, False):
        sys.exit("dbghelp would not start")
    bases = {}
    next_base = 0x10000000
    for line in text.splitlines():
        m = re.search(r"([\w.\-]+\.(?:exe|dll))\+0x([0-9a-fA-F]+)", line)
        if not m:
            if line.strip():
                print(line.rstrip())
            continue
        module, offset = m.group(1), int(m.group(2), 16)
        pdb = os.path.join(folder, os.path.splitext(module)[0] + ".pdb")
        if not os.path.exists(pdb):
            print(line.rstrip())
            continue
        if module not in bases:
            # a .pdb loads without its exe when a base and a size are given
            base = dbghelp.SymLoadModuleEx(process, None, pdb.encode("mbcs"), None, next_base, 0x7000000, None, 0)
            bases[module] = base
            next_base += 0x8000000
        base = bases[module]
        where = ""
        if base:
            sym = SymbolInfo()
            sym.SizeOfStruct = ctypes.sizeof(SymbolInfo) - 1024
            sym.MaxNameLen = 1023
            disp = ctypes.c_uint64(0)
            if dbghelp.SymFromAddr(process, base + offset, ctypes.byref(disp), ctypes.byref(sym)):
                where = sym.Name.decode("utf-8", "replace")
            ln = Line64()
            ln.SizeOfStruct = ctypes.sizeof(Line64)
            d32 = wintypes.DWORD(0)
            if dbghelp.SymGetLineFromAddr64(process, base + offset, ctypes.byref(d32), ctypes.byref(ln)):
                name = ln.FileName.decode("mbcs", "replace").replace("\\", "/")
                where += "   %s:%d" % ("/".join(name.split("/")[-2:]), ln.LineNumber)
        print("%s   %s" % (line.rstrip(), where or "(not found)"))
    dbghelp.SymCleanup(process)


if __name__ == "__main__":
    main()
