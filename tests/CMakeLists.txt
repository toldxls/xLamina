# The automated tests (tools\test.cmd runs them). Not part of a release.
add_executable(xltest xltest.cpp)
target_link_libraries(xltest PRIVATE stackcore)
stackcore_copy_dlls(xltest)
