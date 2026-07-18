cmake_minimum_required(VERSION 3.28)
project(BlackFlow_map_perception LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(MAA_SOURCE_ROOT "" CACHE PATH "MAA source root")
set(MAA_BUILD_ROOT "" CACHE PATH "MumuExtras-enabled MAA build root")
set(MAADEPS_ROOT "${MAA_SOURCE_ROOT}/src/MaaUtils/MaaDeps/vcpkg/installed/maa-x64-windows" CACHE PATH "MaaDeps installation")

if(MAA_SOURCE_ROOT STREQUAL "" OR MAA_BUILD_ROOT STREQUAL "" OR MAADEPS_ROOT STREQUAL "")
    message(FATAL_ERROR "Set MAA_SOURCE_ROOT, MAA_BUILD_ROOT and MAADEPS_ROOT to absolute local paths before configuring.")
endif()

foreach(required_path IN ITEMS "${MAA_SOURCE_ROOT}/include/AsstCaller.h" "${MAA_BUILD_ROOT}/lib/RelWithDebInfo/MaaCore.lib" "${MAA_BUILD_ROOT}/lib/RelWithDebInfo/MaaUtils.lib" "${MAADEPS_ROOT}/lib/opencv_world4.lib")
    if(NOT EXISTS "${required_path}")
        message(FATAL_ERROR "Required local dependency is missing: ${required_path}")
    endif()
endforeach()

add_executable(blackflow_map_perception_mvp_cli
    app/blackflow_edge_cli.cpp
    src/capture/mumu_discovery.cpp
    src/capture/maa_frame_source.cpp
    src/capture/frame_normalizer.cpp
    src/maarin/recognition_bridge.cpp
    src/nodes/grid_reconstructor.cpp
    src/nodes/node_detector.cpp
    src/vision/edge_detector.cpp
    src/metrics/latency_recorder.cpp
    src/model/run_manifest_writer.cpp
)

set_target_properties(blackflow_map_perception_mvp_cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_BINARY_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_BINARY_DIR}/bin"
)

target_include_directories(blackflow_map_perception_mvp_cli PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${MAA_SOURCE_ROOT}/include"
    "${MAA_SOURCE_ROOT}/src/MaaCore"
    "${MAA_SOURCE_ROOT}/src/MaaUtils/include"
    "${MAADEPS_ROOT}/include"
    "${MAADEPS_ROOT}/include/opencv4"
)

target_compile_definitions(blackflow_map_perception_mvp_cli PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(blackflow_map_perception_mvp_cli PRIVATE /W4 /permissive- /utf-8 /WX-)
endif()

target_link_libraries(blackflow_map_perception_mvp_cli PRIVATE
    "${MAA_BUILD_ROOT}/lib/RelWithDebInfo/MaaCore.lib"
    "${MAA_BUILD_ROOT}/lib/RelWithDebInfo/MaaUtils.lib"
    "${MAADEPS_ROOT}/lib/opencv_world4.lib"
    bcrypt
)

set(MAA_RUNTIME_FILES
    MaaCore.dll
    MaaUtils.dll
    opencv_world4_maa.dll
    fastdeploy_ppocr_maa.dll
    onnxruntime_maa.dll
    DirectML.dll
)
foreach(runtime_file IN LISTS MAA_RUNTIME_FILES)
    add_custom_command(TARGET blackflow_map_perception_mvp_cli POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${MAA_BUILD_ROOT}/bin/RelWithDebInfo/${runtime_file}"
            "$<TARGET_FILE_DIR:blackflow_map_perception_mvp_cli>/${runtime_file}"
    )
endforeach()


