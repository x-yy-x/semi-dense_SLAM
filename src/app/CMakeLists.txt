add_executable(slam_app
    main.cpp
)
target_link_libraries(slam_app PRIVATE
    sdslam_core
    sdslam_camera
    sdslam_frontend
    sdslam_mapping
    ${OpenCV_LIBS}
)
