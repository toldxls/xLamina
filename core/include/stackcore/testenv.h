// The developer and test switches are read from the environment through this one function. A release is built
// without XLAMINA_TEST_HOOKS (tools\package.cmd) and reads none of them: the switch's name is not even in the exe.
#pragma once

#include <cstdlib>

namespace stackcore {

inline const char* test_env(const char* name) {
#ifdef XLAMINA_TEST_HOOKS
    return std::getenv(name);
#else
    (void)name;
    return nullptr;
#endif
}

}  // namespace stackcore
