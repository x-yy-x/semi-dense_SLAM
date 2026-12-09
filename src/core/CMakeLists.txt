add_library(sdslam_core STATIC
    camera.cpp
    config.cpp
    map.cpp
)
target_include_directories(sdslam_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_core PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
)
