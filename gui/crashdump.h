// What is left behind when the program closes on an error (an access violation, an exception nobody caught, an
// abort): in the logs' folder, last-crash.txt with the error and the stack as module + offset lines, and
// crash-<session>.dmp, a small dump for a debugger. The next start reads the text into its log, so Help > Report a
// problem carries it; the dump stays on the PC (it can hold folder names) until somebody asks for it. The newest
// three dumps are kept.
//
// A release's xLamina.pdb is kept with the release (tools\package.cmd): with it the offsets become file and line.
#pragma once

#include <QString>

namespace CrashDump {

void install(const QString& dir);   // call once, early: from here on an error that would close the program is written down
QString takeLast();                 // at start: what the previous session's crash wrote (folders taken out, as in the log), else empty
QString peekLast();                 // the same without clearing it: for a report made before a start got that far

#ifdef XLAMINA_TEST_HOOKS
void test(const QString& kind);     // developer aid (--crash-test KIND): null | throw | noexcept | abort | purecall | stack | call | two
#endif

}  // namespace CrashDump
