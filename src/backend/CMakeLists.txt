add_library(sdslam_backend STATIC
    backend.cpp
    global_ba.cpp
    depth_tracks.cpp
    orb_backend.cpp
    orb_loop_detector.cpp
    pose_graph.cpp
)
target_include_directories(sdslam_backend PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_backend PUBLIC
    sdslam_core
    ${OpenCV_LIBS}
)

# 全局 BA 使用 Ceres。默认关闭，保证没有 Ceres 的环境也能编译骨架；
# 安装 Ceres 后加 -DSDSLAM_WITH_CERES=ON 即可启用。
option(SDSLAM_WITH_CERES "启用 Ceres 全局 BA" OFF)
if(SDSLAM_WITH_CERES)
    find_package(Ceres REQUIRED)
    target_link_libraries(sdslam_backend PUBLIC Ceres::ceres)
    target_compile_definitions(sdslam_backend PUBLIC SDSLAM_WITH_CERES=1)
endif()
