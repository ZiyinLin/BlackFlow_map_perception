cmake_minimum_required(VERSION 3.28)
project(BlackFlow_map_perception LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
    include(InstallRequiredSystemLibraries)
    if(NOT CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS)
        message(FATAL_ERROR "No app-local MSVC runtime libraries were found.")
    endif()
endif()

set(MAA_SOURCE_ROOT "" CACHE PATH "MAA source root")
set(MAA_BUILD_ROOT "" CACHE PATH "MumuExtras-enabled MAA build root")
set(MAADEPS_ROOT "${MAA_SOURCE_ROOT}/src/MaaUtils/MaaDeps/vcpkg/installed/maa-x64-windows" CACHE PATH "MaaDeps installation")
set(MAA_RESOURCE_GIT_ROOT "" CACHE PATH "Git worktree used only to export the matching MAA resource tree")
set(MAA_RESOURCE_COMMIT "9df49e5cf0d1ab01f0fabaf26cbd4a1ef91bc56c" CACHE STRING "Exact MAA commit used for runtime resources")

if(MAA_SOURCE_ROOT STREQUAL "" OR MAA_BUILD_ROOT STREQUAL "" OR MAADEPS_ROOT STREQUAL "" OR MAA_RESOURCE_GIT_ROOT STREQUAL "")
    message(FATAL_ERROR "Set MAA_SOURCE_ROOT, MAA_BUILD_ROOT, MAADEPS_ROOT and MAA_RESOURCE_GIT_ROOT to absolute local paths before configuring.")
endif()
string(LENGTH "${MAA_RESOURCE_COMMIT}" MAA_RESOURCE_COMMIT_LENGTH)
if(NOT MAA_RESOURCE_COMMIT_LENGTH EQUAL 40 OR NOT MAA_RESOURCE_COMMIT MATCHES "^[0-9a-fA-F]+$")
    message(FATAL_ERROR "MAA_RESOURCE_COMMIT must be a full 40-character commit hash.")
endif()

foreach(required_path IN ITEMS
    "${MAA_SOURCE_ROOT}/include/AsstCaller.h"
    "${MAA_BUILD_ROOT}/lib/RelWithDebInfo/MaaCore.lib"
    "${MAA_BUILD_ROOT}/lib/RelWithDebInfo/MaaUtils.lib"
    "${MAADEPS_ROOT}/lib/opencv_world4.lib"
    "${MAADEPS_ROOT}/lib/onnxruntime.lib"
    "${CMAKE_CURRENT_SOURCE_DIR}/resources/blackflow/models/corridor_net.onnx"
    "${CMAKE_CURRENT_SOURCE_DIR}/resources/blackflow/models/corridor_net.runtime.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/resources/blackflow/templates_1/manifest.json")
    if(NOT EXISTS "${required_path}")
        message(FATAL_ERROR "Required local dependency is missing: ${required_path}")
    endif()
endforeach()

find_package(Git REQUIRED)
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${MAA_RESOURCE_GIT_ROOT}" rev-parse "${MAA_RESOURCE_COMMIT}^{commit}"
    RESULT_VARIABLE MAA_RESOURCE_COMMIT_RESULT
    OUTPUT_VARIABLE MAA_RESOURCE_COMMIT_RESOLVED
    ERROR_VARIABLE MAA_RESOURCE_COMMIT_ERROR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
string(TOLOWER "${MAA_RESOURCE_COMMIT}" MAA_RESOURCE_COMMIT_NORMALIZED)
string(TOLOWER "${MAA_RESOURCE_COMMIT_RESOLVED}" MAA_RESOURCE_COMMIT_RESOLVED)
if(NOT MAA_RESOURCE_COMMIT_RESULT EQUAL 0 OR
   NOT MAA_RESOURCE_COMMIT_RESOLVED STREQUAL MAA_RESOURCE_COMMIT_NORMALIZED)
    message(FATAL_ERROR
        "Cannot resolve the exact MAA resource commit ${MAA_RESOURCE_COMMIT}: ${MAA_RESOURCE_COMMIT_ERROR}")
endif()
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${MAA_RESOURCE_GIT_ROOT}" cat-file -e
        "${MAA_RESOURCE_COMMIT_RESOLVED}:resource/config.json"
    RESULT_VARIABLE MAA_RESOURCE_TREE_RESULT
    ERROR_VARIABLE MAA_RESOURCE_TREE_ERROR)
if(NOT MAA_RESOURCE_TREE_RESULT EQUAL 0)
    message(FATAL_ERROR
        "MAA resource commit ${MAA_RESOURCE_COMMIT_RESOLVED} does not contain resource/config.json: ${MAA_RESOURCE_TREE_ERROR}")
endif()
string(SUBSTRING "${MAA_RESOURCE_COMMIT_RESOLVED}" 0 12 MAA_RESOURCE_COMMIT_SHORT)

file(GLOB_RECURSE BLACKFLOW_RUNTIME_INPUTS CONFIGURE_DEPENDS LIST_DIRECTORIES false
    "${CMAKE_CURRENT_SOURCE_DIR}/config/*"
    "${CMAKE_CURRENT_SOURCE_DIR}/resources/blackflow/*")
set(BLACKFLOW_RUNTIME_STAGE_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stage_runtime.cmake")
set(BLACKFLOW_RUNTIME_STAGE_STAMP
    "${CMAKE_CURRENT_BINARY_DIR}/bin/.blackflow_runtime_${MAA_RESOURCE_COMMIT_SHORT}.stamp")
add_custom_command(
    OUTPUT "${BLACKFLOW_RUNTIME_STAGE_STAMP}"
    COMMAND "${CMAKE_COMMAND}"
        "-DOUTPUT_ROOT=${CMAKE_CURRENT_BINARY_DIR}/bin"
        "-DPROJECT_CONFIG_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/config"
        "-DBLACKFLOW_RESOURCE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/resources/blackflow"
        "-DMAA_RESOURCE_GIT_ROOT=${MAA_RESOURCE_GIT_ROOT}"
        "-DMAA_RESOURCE_COMMIT=${MAA_RESOURCE_COMMIT_RESOLVED}"
        "-DGIT_EXECUTABLE=${GIT_EXECUTABLE}"
        -P "${BLACKFLOW_RUNTIME_STAGE_SCRIPT}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${BLACKFLOW_RUNTIME_STAGE_STAMP}"
    DEPENDS "${BLACKFLOW_RUNTIME_STAGE_SCRIPT}" ${BLACKFLOW_RUNTIME_INPUTS}
    BYPRODUCTS
        "${CMAKE_CURRENT_BINARY_DIR}/bin/config/tester.default.json"
        "${CMAKE_CURRENT_BINARY_DIR}/bin/config/edge.default.json"
        "${CMAKE_CURRENT_BINARY_DIR}/bin/resources/blackflow/models/corridor_net.runtime.json"
        "${CMAKE_CURRENT_BINARY_DIR}/bin/resources/blackflow/templates_1/manifest.json"
        "${CMAKE_CURRENT_BINARY_DIR}/bin/runtime/resource/config.json"
    COMMENT "Staging complete BlackFlow and matching MAA runtime resources"
    VERBATIM)
add_custom_target(blackflow_runtime_stage ALL DEPENDS "${BLACKFLOW_RUNTIME_STAGE_STAMP}")

add_library(blackflow_perception STATIC
    src/capture/mumu_discovery.cpp
    src/capture/maa_frame_source.cpp
    src/capture/frame_normalizer.cpp
    src/maarin/recognition_bridge.cpp
    src/nodes/grid_reconstructor.cpp
    src/nodes/node_detector.cpp
    src/vision/edge_detector.cpp
    src/render/result_renderer.cpp
    src/metrics/latency_recorder.cpp
    src/model/run_manifest_writer.cpp
    src/perception_engine.cpp
)

target_include_directories(blackflow_perception PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${MAA_SOURCE_ROOT}/include"
    "${MAA_SOURCE_ROOT}/src/MaaCore"
    "${MAA_SOURCE_ROOT}/src/MaaUtils/include"
    "${MAADEPS_ROOT}/include"
    "${MAADEPS_ROOT}/include/opencv4"
)

target_compile_definitions(blackflow_perception PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
if(MSVC)
    target_compile_options(blackflow_perception PRIVATE /W4 /permissive- /utf-8 /WX-)
endif()

target_link_libraries(blackflow_perception PUBLIC
    "${MAA_BUILD_ROOT}/lib/RelWithDebInfo/MaaCore.lib"
    "${MAA_BUILD_ROOT}/lib/RelWithDebInfo/MaaUtils.lib"
    "${MAADEPS_ROOT}/lib/opencv_world4.lib"
    "${MAADEPS_ROOT}/lib/onnxruntime.lib"
    bcrypt
    gdi32
)

add_executable(blackflow_map_perception_mvp_cli app/blackflow_edge_cli.cpp)
target_link_libraries(blackflow_map_perception_mvp_cli PRIVATE blackflow_perception)

add_executable(blackflow_map_perception_gui WIN32 app/blackflow_perception_gui.cpp)
target_link_libraries(blackflow_map_perception_gui PRIVATE blackflow_perception comctl32 comdlg32 shell32 ole32)
target_compile_definitions(blackflow_map_perception_gui PRIVATE UNICODE _UNICODE)

add_executable(corridor_parity_cli app/corridor_parity_cli.cpp)
target_link_libraries(corridor_parity_cli PRIVATE blackflow_perception)

foreach(target_name IN ITEMS blackflow_map_perception_mvp_cli blackflow_map_perception_gui corridor_parity_cli)
    add_dependencies(${target_name} blackflow_runtime_stage)
    set_target_properties(${target_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_BINARY_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_BINARY_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_BINARY_DIR}/bin"
    )
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /utf-8 /WX-)
        target_link_options(${target_name} PRIVATE "/PDBALTPATH:%_PDB%")
    endif()
endforeach()

set(MAA_RUNTIME_FILES
    MaaCore.dll
    MaaUtils.dll
    opencv_world4_maa.dll
    fastdeploy_ppocr_maa.dll
    onnxruntime_maa.dll
    DirectML.dll
)
foreach(target_name IN ITEMS blackflow_map_perception_mvp_cli blackflow_map_perception_gui corridor_parity_cli)
    foreach(runtime_file IN LISTS MAA_RUNTIME_FILES)
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${MAA_BUILD_ROOT}/bin/RelWithDebInfo/${runtime_file}"
                "$<TARGET_FILE_DIR:${target_name}>/${runtime_file}"
        )
    endforeach()
    add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${MAADEPS_ROOT}/bin/onnxruntime_providers_shared_maa.dll"
            "$<TARGET_FILE_DIR:${target_name}>/onnxruntime_providers_shared_maa.dll"
    )
endforeach()
if(MSVC)
    foreach(target_name IN ITEMS blackflow_map_perception_mvp_cli blackflow_map_perception_gui corridor_parity_cli)
        foreach(vc_runtime_file IN LISTS CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS)
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${vc_runtime_file}"
                    "$<TARGET_FILE_DIR:${target_name}>/$<PATH:GET_FILENAME,${vc_runtime_file}>"
            )
        endforeach()
    endforeach()
endif()