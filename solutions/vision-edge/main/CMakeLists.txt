set(VE_SRCS
    ${CMAKE_CURRENT_LIST_DIR}/config.cpp
    ${CMAKE_CURRENT_LIST_DIR}/config_io.cpp
    ${CMAKE_CURRENT_LIST_DIR}/detector.cpp
    ${CMAKE_CURRENT_LIST_DIR}/http_preview.cpp
    ${CMAKE_CURRENT_LIST_DIR}/main.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mqtt_profiles.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mqtt_transport.cpp
    ${CMAKE_CURRENT_LIST_DIR}/parking_config.cpp
    ${CMAKE_CURRENT_LIST_DIR}/parking_profiles.cpp
    ${CMAKE_CURRENT_LIST_DIR}/parking_store.cpp
    ${CMAKE_CURRENT_LIST_DIR}/vb_pipeline.cpp
)

set(VE_INCS ${CMAKE_CURRENT_LIST_DIR})
set(VE_EXPECTED_VB_REV "191f0c8d")

if(NOT VB_ALGO_LIB AND DEFINED ENV{VB_ALGO_LIB})
    set(VB_ALGO_LIB "$ENV{VB_ALGO_LIB}")
endif()
if(NOT VB_ALGO_INCLUDE_DIR AND DEFINED ENV{VB_ALGO_INCLUDE_DIR})
    set(VB_ALGO_INCLUDE_DIR "$ENV{VB_ALGO_INCLUDE_DIR}")
endif()
if(NOT VB_THIRD_PARTY_INCLUDE_DIR AND DEFINED ENV{VB_THIRD_PARTY_INCLUDE_DIR})
    set(VB_THIRD_PARTY_INCLUDE_DIR "$ENV{VB_THIRD_PARTY_INCLUDE_DIR}")
endif()
if(NOT VB_SOURCE_DIR AND DEFINED ENV{VB_SOURCE_DIR})
    set(VB_SOURCE_DIR "$ENV{VB_SOURCE_DIR}")
endif()

if(VB_ALGO_LIB AND VB_ALGO_INCLUDE_DIR)
    if(NOT VB_ALGO_SHA256)
        message(FATAL_ERROR "prebuilt VB_ALGO_LIB requires -DVB_ALGO_SHA256=<approved-hex>")
    endif()
    file(SHA256 "${VB_ALGO_LIB}" _vb_actual_sha)
    if(NOT _vb_actual_sha STREQUAL VB_ALGO_SHA256)
        message(FATAL_ERROR "libvb_algo.a SHA-256 mismatch: expected ${VB_ALGO_SHA256}, got ${_vb_actual_sha}")
    endif()
    message(STATUS "vision-edge: verified prebuilt vb_algo sha256=${_vb_actual_sha}")
    if(NOT VB_THIRD_PARTY_INCLUDE_DIR)
        set(VB_THIRD_PARTY_INCLUDE_DIR "${VB_ALGO_INCLUDE_DIR}/vb/third_party")
    endif()
    add_library(vb_algo_prebuilt STATIC IMPORTED GLOBAL)
    set_target_properties(vb_algo_prebuilt PROPERTIES
        IMPORTED_LOCATION "${VB_ALGO_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${VB_ALGO_INCLUDE_DIR};${VB_THIRD_PARTY_INCLUDE_DIR}"
    )
    list(APPEND VE_INCS "${VB_ALGO_INCLUDE_DIR}" "${VB_THIRD_PARTY_INCLUDE_DIR}")
    set(VE_VB_TARGET vb_algo_prebuilt)
elseif(VB_SOURCE_DIR AND EXISTS "${VB_SOURCE_DIR}/core-cpp/vb/CMakeLists.txt")
    execute_process(
        COMMAND git -C "${VB_SOURCE_DIR}" rev-parse --short=8 HEAD
        OUTPUT_VARIABLE _vb_git_rev ERROR_VARIABLE _vb_rev_err
        RESULT_VARIABLE _vb_rev_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _vb_rev_rc EQUAL 0)
        message(FATAL_ERROR "Failed to read VB_SOURCE_DIR revision (rc=${_vb_rev_rc}): ${_vb_rev_err}")
    endif()
    if(NOT _vb_git_rev STREQUAL VE_EXPECTED_VB_REV)
        message(FATAL_ERROR "VB_SOURCE_DIR revision mismatch: expected ${VE_EXPECTED_VB_REV}, got '${_vb_git_rev}'")
    endif()
    execute_process(
        COMMAND git -C "${VB_SOURCE_DIR}" status --porcelain -- core-cpp/vb
        OUTPUT_VARIABLE _vb_dirty ERROR_VARIABLE _vb_dirty_err
        RESULT_VARIABLE _vb_dirty_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _vb_dirty_rc EQUAL 0)
        message(FATAL_ERROR "Failed to verify VB_SOURCE_DIR cleanliness (rc=${_vb_dirty_rc}): ${_vb_dirty_err}")
    endif()
    if(NOT _vb_dirty STREQUAL "")
        message(FATAL_ERROR "VB_SOURCE_DIR core-cpp/vb has uncommitted modifications:\n${_vb_dirty}")
    endif()
    message(STATUS "vision-edge: building vb_algo from clean ${VB_SOURCE_DIR} @ ${_vb_git_rev}")
    set(VB_TESTS OFF CACHE BOOL "" FORCE)
    set(VB_BUILD_C_API OFF CACHE BOOL "" FORCE)
    set(VB_WITH_GST OFF CACHE BOOL "" FORCE)
    set(VB_WITH_JPEG OFF CACHE BOOL "" FORCE)
    set(VB_WITH_TLS OFF CACHE BOOL "" FORCE)
    set(VB_BACKENDS "" CACHE STRING "" FORCE)
    add_subdirectory("${VB_SOURCE_DIR}/core-cpp/vb" "${CMAKE_BINARY_DIR}/vb_algo_build" EXCLUDE_FROM_ALL)
    list(APPEND VE_INCS "${VB_SOURCE_DIR}/core-cpp/vb/include" "${VB_SOURCE_DIR}/core-cpp/vb/third_party")
    set(VE_VB_TARGET vb_algo)
else()
    message(FATAL_ERROR "vision-edge requires VB_ALGO_LIB+VB_ALGO_INCLUDE_DIR or VB_SOURCE_DIR pointing to retail-vision (${VE_EXPECTED_VB_REV})")
endif()

add_compile_definitions(VISION_EDGE_WITH_MOSQUITTO=1 VISION_EDGE_WITH_OPENCV=1)

component_register(
    COMPONENT_NAME main
    SRCS ${VE_SRCS}
    INCLUDE_DIRS ${VE_INCS}
    PRIVATE_REQUIREDS app_framework privacy_blur onvif_meta onvif_service json sscma-micro sophgo rtsp_server ha_mqtt debug_stream geometry mosquitto crypto dl pthread ${VE_VB_TARGET}
    REQUIREDS opencv_core opencv_imgcodecs opencv_imgproc
)
