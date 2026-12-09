add_executable(test_core
    test_core.cpp
)
target_link_libraries(test_core PRIVATE
    sdslam_core
    ${OpenCV_LIBS}
)
add_test(NAME core COMMAND test_core)

add_executable(test_backend
    test_backend.cpp
)
target_link_libraries(test_backend PRIVATE
    sdslam_backend
    sdslam_mapping
    ${OpenCV_LIBS}
)
add_test(NAME backend COMMAND test_backend)

add_executable(test_app
    test_app.cpp
)
target_link_libraries(test_app PRIVATE
    sdslam_system
    ${OpenCV_LIBS}
)
add_test(NAME app COMMAND test_app)
