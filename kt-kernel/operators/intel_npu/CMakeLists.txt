find_package(OpenVINO CONFIG REQUIRED COMPONENTS Runtime)
add_library(kt_intel_npu_prefill STATIC prefill.cpp)
target_link_libraries(kt_intel_npu_prefill PRIVATE openvino::runtime ggml)
target_include_directories(kt_intel_npu_prefill PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/../third_party")
target_compile_options(kt_intel_npu_prefill PRIVATE -mavx2 -mf16c -mfma -ffp-contract=off)

# setuptools packages the build artifact directly, including when conda
# selects the install RPATH for that artifact.
get_target_property(_kt_openvino_runtime openvino::runtime LOCATION)
get_filename_component(_kt_openvino_libdir "${_kt_openvino_runtime}" DIRECTORY)
set_property(TARGET ${PROJECT_NAME} APPEND PROPERTY BUILD_RPATH "${_kt_openvino_libdir}")
set_property(TARGET ${PROJECT_NAME} APPEND PROPERTY INSTALL_RPATH "${_kt_openvino_libdir}")
