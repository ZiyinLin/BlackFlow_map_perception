cmake_minimum_required(VERSION 3.28)

foreach(required_variable IN ITEMS OUTPUT_ROOT PROJECT_CONFIG_ROOT BLACKFLOW_RESOURCE_ROOT MAA_RESOURCE_GIT_ROOT MAA_RESOURCE_COMMIT GIT_EXECUTABLE)
    if(NOT DEFINED ${required_variable} OR "${${required_variable}}" STREQUAL "")
        message(FATAL_ERROR "stage_runtime.cmake requires ${required_variable}")
    endif()
endforeach()

foreach(required_directory IN ITEMS "${PROJECT_CONFIG_ROOT}" "${BLACKFLOW_RESOURCE_ROOT}" "${MAA_RESOURCE_GIT_ROOT}")
    if(NOT IS_DIRECTORY "${required_directory}")
        message(FATAL_ERROR "Runtime staging input directory is missing: ${required_directory}")
    endif()
endforeach()

set(archive_path "${OUTPUT_ROOT}/.maa_resource_${MAA_RESOURCE_COMMIT}.zip")
set(extract_root "${OUTPUT_ROOT}/.maa_resource_stage")

file(REMOVE_RECURSE
    "${OUTPUT_ROOT}/config"
    "${OUTPUT_ROOT}/resources/blackflow"
    "${OUTPUT_ROOT}/runtime/resource"
    "${extract_root}")
file(REMOVE "${archive_path}")
file(MAKE_DIRECTORY
    "${OUTPUT_ROOT}/config"
    "${OUTPUT_ROOT}/resources/blackflow"
    "${OUTPUT_ROOT}/runtime"
    "${extract_root}")

file(COPY "${PROJECT_CONFIG_ROOT}/" DESTINATION "${OUTPUT_ROOT}/config")
file(COPY "${BLACKFLOW_RESOURCE_ROOT}/" DESTINATION "${OUTPUT_ROOT}/resources/blackflow")

execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${MAA_RESOURCE_GIT_ROOT}" archive
        --format=zip
        "--output=${archive_path}"
        "${MAA_RESOURCE_COMMIT}"
        resource
    RESULT_VARIABLE archive_result
    OUTPUT_VARIABLE archive_output
    ERROR_VARIABLE archive_error)
if(NOT archive_result EQUAL 0)
    message(FATAL_ERROR "Cannot export matching MAA resource tree: ${archive_error}${archive_output}")
endif()

execute_process(
    COMMAND "${CMAKE_COMMAND}" -E tar xf "${archive_path}"
    WORKING_DIRECTORY "${extract_root}"
    RESULT_VARIABLE extract_result
    OUTPUT_VARIABLE extract_output
    ERROR_VARIABLE extract_error)
if(NOT extract_result EQUAL 0)
    message(FATAL_ERROR "Cannot extract matching MAA resource tree: ${extract_error}${extract_output}")
endif()
if(NOT EXISTS "${extract_root}/resource/config.json")
    message(FATAL_ERROR "Exported MAA resource tree does not contain resource/config.json")
endif()

file(COPY "${extract_root}/resource" DESTINATION "${OUTPUT_ROOT}/runtime")
file(REMOVE_RECURSE "${extract_root}")
file(REMOVE "${archive_path}")

if(NOT EXISTS "${OUTPUT_ROOT}/config/tester.default.json")
    message(FATAL_ERROR "Staged runtime is missing config/tester.default.json")
endif()
if(NOT EXISTS "${OUTPUT_ROOT}/config/edge.default.json")
    message(FATAL_ERROR "Staged runtime is missing config/edge.default.json")
endif()
if(NOT EXISTS "${OUTPUT_ROOT}/resources/blackflow/models/corridor_net.runtime.json")
    message(FATAL_ERROR "Staged runtime is missing CorridorNet runtime manifest")
endif()
if(NOT EXISTS "${OUTPUT_ROOT}/resources/blackflow/templates_1/manifest.json")
    message(FATAL_ERROR "Staged runtime is missing the template manifest")
endif()
if(NOT EXISTS "${OUTPUT_ROOT}/runtime/resource/config.json")
    message(FATAL_ERROR "Staged runtime is missing MAA resource/config.json")
endif()