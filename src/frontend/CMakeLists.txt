add_library(sdslam_frontend STATIC
    tracker.cpp
)
target_include_directories(sdslam_frontend PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_frontend PUBLIC
    sdslam_core
    ${OpenCV_LIBS}
)
