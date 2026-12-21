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

add_executable(test_frontend
    test_frontend.cpp
)
target_link_libraries(test_frontend PRIVATE
    sdslam_frontend
    sdslam_camera
    ${OpenCV_LIBS}
)
add_test(NAME frontend COMMAND test_frontend config/camera_phone_photo.yaml)
set_tests_properties(frontend PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

add_executable(test_tracker test_tracker.cpp)
target_link_libraries(test_tracker PRIVATE sdslam_frontend)
add_test(NAME tracker COMMAND test_tracker)
set_tests_properties(tracker PROPERTIES WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
