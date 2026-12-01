cmake_minimum_required(VERSION 3.18)

# Compute capability: override with -DCMAKE_CUDA_ARCHITECTURES=80 etc.
# Must be set BEFORE project() enables the CUDA language.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

project(gpgpu LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo -Xptxas=-v")

# Helper headers (helper_cuda.h, helper_timer.h, ...) from the CUDA samples.
# Where they are taken from, in order of priority:
#   -DCUDA_HELPERS_DIR=<path>   explicit directory
#   -DUSE_SYSTEM_HELPERS=ON     <CUDA install>/samples/Common, if present
#   default                     the copy shipped in common/
set(CUDA_HELPERS_DIR "" CACHE PATH "Directory containing helper_cuda.h (empty = automatic)")
option(USE_SYSTEM_HELPERS "Use samples/Common from the CUDA installation if available" OFF)

set(_local_helpers ${CMAKE_CURRENT_SOURCE_DIR}/common)
if(CUDA_HELPERS_DIR)
  if(NOT EXISTS ${CUDA_HELPERS_DIR}/helper_cuda.h)
    message(FATAL_ERROR "helper_cuda.h not found in CUDA_HELPERS_DIR=${CUDA_HELPERS_DIR}")
  endif()
  set(_helpers_dir ${CUDA_HELPERS_DIR})
elseif(USE_SYSTEM_HELPERS)
  foreach(_d ${CUDAToolkit_LIBRARY_ROOT}/samples/Common ${CUDAToolkit_BIN_DIR}/../samples/Common)
    if(NOT _helpers_dir AND EXISTS ${_d}/helper_cuda.h)
      get_filename_component(_helpers_dir ${_d} REALPATH)
    endif()
  endforeach()
  if(NOT _helpers_dir)
    message(WARNING "samples/Common not found in the CUDA installation, using ${_local_helpers}")
    set(_helpers_dir ${_local_helpers})
  endif()
else()
  set(_helpers_dir ${_local_helpers})
endif()
message(STATUS "CUDA helper headers: ${_helpers_dir}")

add_library(cuda_helpers INTERFACE)
target_include_directories(cuda_helpers INTERFACE ${_helpers_dir})
# Link the CUDA runtime explicitly: targets with only .cpp sources
# (e.g. deviceQuery) would otherwise not get it and fail to link.
target_link_libraries(cuda_helpers INTERFACE CUDA::cudart)

# add_cuda_exercise(<name> <source>)
function(add_cuda_exercise name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE cuda_helpers ${ARGN})
endfunction()

add_subdirectory(introduction)
add_subdirectory(reduction)
add_subdirectory(performance)
add_subdirectory(matvec)
