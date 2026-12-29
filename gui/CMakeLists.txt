set(CMAKE_AUTOMOC ON)
qt_add_executable(xlamina WIN32
    main.cpp
    mainwindow.cpp mainwindow.h
    imageview.cpp imageview.h
    compare.cpp compare.h
    panorama.cpp panorama.h
    framegraph.cpp framegraph.h
    depthview.cpp depthview.h
    crashdump.cpp crashdump.h
    diaglog.cpp diaglog.h
    dustdialog.cpp dustdialog.h
    sweepdialog.cpp sweepdialog.h
    worker.cpp worker.h
    prefs.cpp prefs.h
    benchmark.cpp benchmark.h
    updater.cpp updater.h
    hwmon.cpp hwmon.h
    liveplayer.cpp liveplayer.h
    xlamina.rc
    ${CMAKE_SOURCE_DIR}/cli/utf8.manifest)
# the window / taskbar icon, from the PNG sizes (PNG needs no image plugin)
qt_add_resources(xlamina "icons" PREFIX "/" BASE "icon" FILES
    icon/xlamina-16.png icon/xlamina-24.png icon/xlamina-32.png icon/xlamina-48.png
    icon/xlamina-64.png icon/xlamina-128.png icon/xlamina-256.png)
# the list of changes, in the program itself (Help > What's new)
qt_add_resources(xlamina "changelog" PREFIX "/" BASE "${CMAKE_SOURCE_DIR}" FILES ${CMAKE_SOURCE_DIR}/CHANGELOG.md)
# the developer and test aids (the manual's screen grabs): not in a release
if(XLAMINA_TEST_HOOKS)
  target_sources(xlamina PRIVATE manualshots.cpp manualshots.h)
endif()
target_link_libraries(xlamina PRIVATE stackcore Qt6::Widgets Qt6::Network dbghelp)
target_include_directories(xlamina PRIVATE ${CMAKE_SOURCE_DIR}/cli)
set_target_properties(xlamina PROPERTIES OUTPUT_NAME "xLamina")
stackcore_copy_dlls(xlamina)
install(TARGETS xlamina RUNTIME DESTINATION .)
