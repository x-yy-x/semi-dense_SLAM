add_library(sdslam_mapping STATIC
    mapper.cpp
)
target_include_directories(sdslam_mapping PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(sdslam_mapping PUBLIC
    sdslam_core
    ${OpenCV_LIBS}
)
