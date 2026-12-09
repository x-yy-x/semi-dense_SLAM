cmake_minimum_required(VERSION 3.20)
project(semi_dense_slam VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    # /utf-8 保证源码中的中文注释按 UTF-8 解析
    add_compile_options(/utf-8 /W3 /permissive-)
endif()

find_package(OpenCV REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION}: ${OpenCV_DIR}")

find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
    # 没有系统/vcpkg Eigen 时，下载一份头文件到构建目录。
    set(EIGEN_VERSION 3.4.0)
    set(EIGEN_ROOT "${CMAKE_BINARY_DIR}/third_party/eigen-${EIGEN_VERSION}")
    if(NOT EXISTS "${EIGEN_ROOT}/Eigen/Core")
        set(EIGEN_ARCHIVE "${CMAKE_BINARY_DIR}/eigen-${EIGEN_VERSION}.zip")
        message(STATUS "下载 Eigen ${EIGEN_VERSION}")
        file(DOWNLOAD
            "https://gitlab.com/libeigen/eigen/-/archive/${EIGEN_VERSION}/eigen-${EIGEN_VERSION}.zip"
            "${EIGEN_ARCHIVE}"
            SHOW_PROGRESS
            TLS_VERIFY ON)
        file(ARCHIVE_EXTRACT INPUT "${EIGEN_ARCHIVE}"
             DESTINATION "${CMAKE_BINARY_DIR}/third_party")
    endif()
    add_library(eigen INTERFACE)
    target_include_directories(eigen INTERFACE "${EIGEN_ROOT}")
    add_library(Eigen3::Eigen ALIAS eigen)
else()
    message(STATUS "使用已安装的 Eigen3: ${Eigen3_DIR}")
endif()

enable_testing()

add_subdirectory(src/core)
add_subdirectory(src/camera)
add_subdirectory(src/frontend)
add_subdirectory(src/mapping)
add_subdirectory(src/backend)
add_subdirectory(src/app)
add_subdirectory(tests)
