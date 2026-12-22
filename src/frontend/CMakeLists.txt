add_library(sdslam_frontend STATIC
    tracker.cpp
    direct_tracker.cpp
    fixed_depth_tracker.cpp
    preprocessor.cpp
)
target_include_directories(sdslam_frontend PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_frontend PUBLIC
    sdslam_core
    ${OpenCV_LIBS}
)

add_executable(frontend_preview preview.cpp)
target_link_libraries(frontend_preview PRIVATE sdslam_camera sdslam_frontend ${OpenCV_LIBS})
