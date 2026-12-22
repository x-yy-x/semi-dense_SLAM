add_library(sdslam_system STATIC
    frame_queue.cpp
    slam_system.cpp
)
target_include_directories(sdslam_system PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_system PUBLIC
    sdslam_core
    sdslam_camera
    sdslam_frontend
    sdslam_mapping
    sdslam_backend
    ${OpenCV_LIBS}
    Eigen3::Eigen
)

add_executable(slam_app
    main.cpp
    online.cpp
)
target_link_libraries(slam_app PRIVATE
    sdslam_system
    sdslam_viz
    ${OpenCV_LIBS}
)
