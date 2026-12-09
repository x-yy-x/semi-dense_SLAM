add_executable(test_core
    test_core.cpp
)
target_link_libraries(test_core PRIVATE
    sdslam_core
    ${OpenCV_LIBS}
)
add_test(NAME core COMMAND test_core)
