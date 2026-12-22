add_library(sdslam_mapping STATIC
    mapper.cpp
    triangulation.cpp
    epipolar_search.cpp
    depth_observation.cpp
    depth_filter.cpp
    depth_propagation.cpp
    keyframe_manager.cpp
    semi_dense_mapper.cpp
    pose_sequence.cpp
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
add_executable(test_keyframe_mapping ${PROJECT_SOURCE_DIR}/tests/test_keyframe_mapping.cpp)
target_link_libraries(test_keyframe_mapping PRIVATE sdslam_mapping)
add_test(NAME mapping_keyframes COMMAND test_keyframe_mapping)
add_executable(test_semi_dense_mapper ${PROJECT_SOURCE_DIR}/tests/test_semi_dense_mapper.cpp)
target_link_libraries(test_semi_dense_mapper PRIVATE sdslam_mapping)
add_test(NAME mapping_pipeline COMMAND test_semi_dense_mapper)
add_executable(test_mapping_config ${PROJECT_SOURCE_DIR}/tests/test_mapping_config.cpp)
target_link_libraries(test_mapping_config PRIVATE sdslam_mapping)
add_test(NAME mapping_config COMMAND test_mapping_config)
target_include_directories(sdslam_mapping PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_mapping PUBLIC
    sdslam_core
    ${OpenCV_LIBS}
)

# 当前公共根构建尚未注册 viz；暂由 B 的模块注册，后续可由 C 移回根目录。
if(NOT TARGET sdslam_viz)
    add_subdirectory(${PROJECT_SOURCE_DIR}/src/viz ${PROJECT_BINARY_DIR}/src/viz)
endif()
add_executable(map_from_poses map_from_poses.cpp)
target_link_libraries(map_from_poses PRIVATE sdslam_mapping sdslam_viz)
add_executable(evaluate_mapping_depth evaluate_mapping_depth.cpp)
target_link_libraries(evaluate_mapping_depth PRIVATE sdslam_core ${OpenCV_LIBS})
add_executable(test_pose_sequence ${PROJECT_SOURCE_DIR}/tests/test_pose_sequence.cpp)
target_link_libraries(test_pose_sequence PRIVATE sdslam_mapping)
add_test(NAME mapping_pose_sequence COMMAND test_pose_sequence)
# 协作规范要求集成测试不进入默认集合；显式启用后生成自包含合成数据。
option(SDSLAM_MAPPING_CLI_TESTS "Enable synthetic mapping CLI integration test" OFF)
if(SDSLAM_MAPPING_CLI_TESTS)
    # 使用真实 SlamSystem，测试接线仅存在于 B 的测试中，不修改 app/main。
    add_executable(test_mapping_system ${PROJECT_SOURCE_DIR}/tests/test_mapping_system.cpp)
    target_link_libraries(test_mapping_system PRIVATE sdslam_system sdslam_viz)
    add_test(NAME mapping_system COMMAND test_mapping_system
        "${PROJECT_BINARY_DIR}/mapping_system_artifacts")
    add_test(NAME mapping_cli COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:map_from_poses>"
        "-DFIXTURE=$<TARGET_FILE:test_pose_sequence>"
        "-DEVALUATOR=$<TARGET_FILE:evaluate_mapping_depth>"
        "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli_test"
        -P ${PROJECT_SOURCE_DIR}/tests/test_map_cli.cmake)
endif()
