add_library(sdslam_mapping STATIC
    mapper.cpp
    triangulation.cpp
    epipolar_search.cpp
    depth_observation.cpp
    depth_filter.cpp
)

# B 模块的独立数值测试；在本模块注册，避免修改公共测试构建文件。
add_executable(test_mapping ${PROJECT_SOURCE_DIR}/tests/test_mapping.cpp)
target_link_libraries(test_mapping PRIVATE sdslam_mapping)
add_test(NAME mapping COMMAND test_mapping)
add_executable(test_epipolar ${PROJECT_SOURCE_DIR}/tests/test_epipolar.cpp)
target_link_libraries(test_epipolar PRIVATE sdslam_mapping)
add_test(NAME mapping_epipolar COMMAND test_epipolar)
add_executable(test_depth_filter ${PROJECT_SOURCE_DIR}/tests/test_depth_filter.cpp)
target_link_libraries(test_depth_filter PRIVATE sdslam_mapping)
add_test(NAME mapping_depth_filter COMMAND test_depth_filter)
target_include_directories(sdslam_mapping PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_mapping PUBLIC
    sdslam_core
    ${OpenCV_LIBS}
)
