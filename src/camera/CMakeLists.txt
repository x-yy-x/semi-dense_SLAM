add_library(sdslam_camera STATIC
    calibration.cpp
    video_source.cpp
)
target_include_directories(sdslam_camera PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_camera PUBLIC
    sdslam_core
    ${OpenCV_LIBS}
)
if(WIN32)
    target_link_libraries(sdslam_camera PUBLIC ws2_32)
endif()
