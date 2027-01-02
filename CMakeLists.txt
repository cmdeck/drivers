cmake_minimum_required(VERSION 3.21)
project(cmdeck_drivers VERSION 0.1.0 LANGUAGES CXX)

option(CMDECK_DRIVERS_BUILD_TESTS "Build cmdeck_drivers host unit tests" ${PROJECT_IS_TOP_LEVEL})
option(CMDECK_DRIVERS_BUILD_DRVS "Build signed ELF64 *.drv driver modules (freestanding)" ON)

if(NOT TARGET cmdeck::kernel)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../kernel/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../kernel" "${CMAKE_CURRENT_BINARY_DIR}/kernel" EXCLUDE_FROM_ALL)
    else()
        find_package(cmdeck_kernel REQUIRED CONFIG)
    endif()
endif()

set(CMDECK_DRIVERS_BOOT_SOURCES
    src/boot_drivers.cpp
    src/input/ps2_kbd_x86.cpp
    src/input/dw_i2c.cpp
    src/input/i2c_hid.cpp
    src/net/e1000.cpp
    src/net/nic_intel_e1000e.cpp
    src/net/nic_intel_igc.cpp
    src/net/nic_realtek_r8169.cpp
    src/net/nic_registry.cpp
    src/net/virtio_net.cpp
    src/storage/ahci.cpp
    src/storage/nvme.cpp
    src/storage/sdhci_pci.cpp
    src/storage/virtio_blk.cpp
    src/storage/vmd_pci.cpp
    src/usb/xhci.cpp
    src/usb/xhci_controller_registry.cpp
    src/usb/controllers/xhci_intel_pch.cpp
    src/usb/controllers/xhci_amd_fch.cpp
    src/usb/controllers/xhci_qemu.cpp
    src/usb/usb_core.cpp
    src/usb/usb_hub.cpp
    src/usb/usb_hid.cpp
    src/usb/usb_msc.cpp
    src/usb/usb_net.cpp
    src/usb/net/usb_net_cdc_ncm.cpp
    src/usb/net/usb_net_rtl8153.cpp
    src/usb/usb_audio_card_registry.cpp
    src/usb/cards/card_motu_m_series.cpp
    src/usb/usb_audio_desc.cpp
    src/usb/usb_audio_pcm.cpp
    src/usb/usb_audio.cpp
    src/video/ramfb.cpp
    src/video/virtio_gpu.cpp
    src/video/virgl_glsl_tgsi.cpp
    src/video/virgl_gles3.cpp
)

set(CMDECK_DRIVERS_EXTRA_SOURCES
    src/audio/hda_codec_registry.cpp
    src/audio/hda_controller.cpp
    src/audio/keel_audiodevice_pal.cpp
    src/audio/usb_audio_adapter.cpp
    src/audio/codecs/hda_codec_generic.cpp
    src/audio/codecs/hda_codec_realtek_alc.cpp
    src/audio/codecs/hda_codec_hdmi.cpp
    src/video/intel/intel_gtt.cpp
    src/video/intel/intel_display.cpp
    src/video/intel/intel_eu_codegen.cpp
    src/video/intel/intel_ring_3d.cpp
    src/video/intel/intel_gles3.cpp
    src/video/amd/amd_ip_discovery.cpp
    src/video/amd/amd_display.cpp
    src/video/nvidia/nvidia_chip.cpp
    src/video/nvidia/nvidia_display.cpp
    src/video/nvidia/nvidia_mmu.cpp
    src/video/nvidia/nvidia_gsp.cpp
    src/video/nvidia/nvidia_sass_codegen.cpp
    src/video/nvidia/nvidia_compute.cpp
    src/video/rpi/vc_mailbox.cpp
    src/video/rpi/bcm_hvs_display.cpp
    src/video/rpi/v3d_mmu_cle.cpp
    src/video/rpi/v3d_qpu_codegen.cpp
    src/video/rpi/v3d_gles3.cpp
    src/video/rockchip/rk_vop2_display.cpp
    src/video/mali/mali_mmu.cpp
    src/video/mali/mali_jm_csf.cpp
    src/video/mali/mali_codegen.cpp
    src/video/mali/mali_gles3.cpp
)

add_library(cmdeck_drivers STATIC ${CMDECK_DRIVERS_BOOT_SOURCES} ${CMDECK_DRIVERS_EXTRA_SOURCES})
add_library(cmdeck::drivers ALIAS cmdeck_drivers)
target_compile_features(cmdeck_drivers PUBLIC cxx_std_20)
target_include_directories(cmdeck_drivers PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(cmdeck_drivers PUBLIC cmdeck::kernel)

if(CMAKE_SYSTEM_NAME STREQUAL "Generic" OR CMDECK_KERNEL_FREESTANDING)
    target_compile_options(cmdeck_drivers PRIVATE -Wall -Wextra)
    if(DEFINED KEEL_AUDIODEVICE_ROOT_DIR AND EXISTS "${KEEL_AUDIODEVICE_ROOT_DIR}/src/audiodevice_internal.h")
        target_include_directories(cmdeck_drivers PRIVATE
            "${KEEL_AUDIODEVICE_ROOT_DIR}/include"
            "${KEEL_AUDIODEVICE_ROOT_DIR}/src"
        )
        target_compile_definitions(cmdeck_drivers PRIVATE CMDECK_DRIVERS_HAS_KEEL_AUDIODEVICE=1)
    endif()
    if(CMDECK_DRIVERS_BUILD_DRVS)
        set(_CMDECK_LLD_HINTS
            "C:/Program Files/LLVM/bin"
            "C:/Program Files/Microsoft Visual Studio/2022/Professional/VC/Tools/Llvm/x64/bin"
            "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/Llvm/x64/bin"
            "C:/Program Files/Microsoft Visual Studio/2022/Enterprise/VC/Tools/Llvm/x64/bin"
        )
        find_program(CMDECK_DRV_LLD NAMES ld.lld ld.lld.exe HINTS ${_CMDECK_LLD_HINTS})
        if(CMDECK_DRV_LLD)
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
                set(_DRV_TARGET_FLAGS --target=aarch64-none-elf -mcpu=cortex-a72)
            elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
                set(_DRV_TARGET_FLAGS --target=riscv64-unknown-none-elf -march=rv64imafdc_zicsr_zifencei -mabi=lp64d -mcmodel=medany -mno-relax)
            elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "loongarch64")
                if(KEEL_CXX_SUBCMD)
                    set(_DRV_TARGET_FLAGS ${KEEL_CXX_SUBCMD} -target ${KEEL_LOONGARCH64_TARGET} -fno-sanitize=undefined)
                else()
                    set(_DRV_TARGET_FLAGS --target=loongarch64-unknown-none-elf)
                endif()
            else()
                set(_DRV_TARGET_FLAGS --target=x86_64-unknown-none-elf -mno-red-zone)
            endif()

            set(_DRV_INC_FLAGS
                "-I${CMDECK_KERNEL_SOURCE_DIR}/include"
                "-I${KEEL_ROOT_DIR}/include"
            )
            foreach(_SYS_INC IN LISTS CMDECK_FREESTANDING_SYS_INCS)
                list(APPEND _DRV_INC_FLAGS "-isystem${_SYS_INC}")
            endforeach()

            set(_DIAG_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/drv/diag_drv.cpp")
            set(_DIAG_OBJ "${CMAKE_CURRENT_BINARY_DIR}/diag_drv.o")
            set(_DIAG_RAW "${CMAKE_CURRENT_BINARY_DIR}/diag_raw.elf")
            add_custom_command(
                OUTPUT "${_DIAG_OBJ}"
                COMMAND "${CMAKE_CXX_COMPILER}" ${_DRV_TARGET_FLAGS}
                    -ffreestanding -fno-exceptions -fno-rtti -nostdlib -nostdinc++ -fno-stack-protector
                    -O2 -std=c++20 -DKEEL_FREESTANDING=1 -DCMDECK_BUILDING_DRV=1
                    -fPIC ${_DRV_INC_FLAGS} -c "${_DIAG_SRC}" -o "${_DIAG_OBJ}"
                DEPENDS "${_DIAG_SRC}"
                        "${CMDECK_KERNEL_SOURCE_DIR}/include/cmdeck/abi/abi.h"
                        "${CMDECK_KERNEL_SOURCE_DIR}/include/cmdeck/abi/driver_abi.h"
                COMMENT "Compiling ELF64 driver module diag_drv.o"
                VERBATIM
            )
            add_custom_command(
                OUTPUT "${_DIAG_RAW}"
                COMMAND "${CMDECK_DRV_LLD}" -shared -z max-page-size=4096 -z separate-code -z now -z noexecstack
                    "${_DIAG_OBJ}" -o "${_DIAG_RAW}"
                DEPENDS "${_DIAG_OBJ}"
                COMMENT "Linking unsigned ELF64 driver diag_raw.elf"
                VERBATIM
            )
            add_custom_target(cmdeck_drv_diag_raw ALL DEPENDS "${_DIAG_RAW}")
            set(CMDECK_DIAG_DRV_RAW_PATH "${_DIAG_RAW}" CACHE INTERNAL "Unsigned diag.drv ELF64 path")

            set(_NVCOMP_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/drv/nvidia_compute_drv.cpp")
            set(_NVCOMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/nvidia_compute_drv.o")
            set(_NVCOMP_RAW "${CMAKE_CURRENT_BINARY_DIR}/nvidia_compute_raw.elf")
            add_custom_command(
                OUTPUT "${_NVCOMP_OBJ}"
                COMMAND "${CMAKE_CXX_COMPILER}" ${_DRV_TARGET_FLAGS}
                    -ffreestanding -fno-exceptions -fno-rtti -nostdlib -nostdinc++ -fno-stack-protector
                    -O2 -std=c++20 -DKEEL_FREESTANDING=1 -DCMDECK_BUILDING_DRV=1
                    -fPIC ${_DRV_INC_FLAGS} -c "${_NVCOMP_SRC}" -o "${_NVCOMP_OBJ}"
                DEPENDS "${_NVCOMP_SRC}"
                        "${CMDECK_KERNEL_SOURCE_DIR}/include/cmdeck/abi/abi.h"
                        "${CMDECK_KERNEL_SOURCE_DIR}/include/cmdeck/abi/driver_abi.h"
                COMMENT "Compiling ELF64 driver module nvidia_compute_drv.o"
                VERBATIM
            )
            add_custom_command(
                OUTPUT "${_NVCOMP_RAW}"
                COMMAND "${CMDECK_DRV_LLD}" -shared -z max-page-size=4096 -z separate-code -z now -z noexecstack
                    "${_NVCOMP_OBJ}" -o "${_NVCOMP_RAW}"
                DEPENDS "${_NVCOMP_OBJ}"
                COMMENT "Linking unsigned ELF64 driver nvidia_compute_raw.elf"
                VERBATIM
            )
            add_custom_target(cmdeck_drv_nvidia_compute_raw ALL DEPENDS "${_NVCOMP_RAW}")
            set(CMDECK_NVIDIA_COMPUTE_DRV_RAW_PATH "${_NVCOMP_RAW}" CACHE INTERNAL "Unsigned nvidia_compute.drv ELF64 path")
        endif()
    endif()
else()
    if(CMDECK_DRIVERS_BUILD_TESTS)
        enable_testing()
        add_executable(test_drivers_host tests/test_drivers_host.cpp)
        target_link_libraries(test_drivers_host PRIVATE cmdeck::drivers)
        add_test(NAME test_drivers_host COMMAND test_drivers_host)

        if(COMMAND keel_enforce_guidelines)
            keel_enforce_guidelines(cmdeck_drivers
                SCOPE ALL
                BAN_STL ON
                BAN_RAW_INTS ALL
                BAN_RAW_FLOATS ALL
                BAN_ARITHMETIC_STATIC_CAST ALL
                BAN_VOID_CAST ALL
                ALLOW_STDEXCEPT OFF
                HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
                SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
                STANDALONE_HEADERS ON
                TEST_NAME test_drivers_guidelines_headers
                WARNINGS ON
                WARNINGS_AS_ERRORS OFF
            )
            keel_enforce_guidelines(test_drivers_host
                SCOPE ALL
                BAN_STL ON
                BAN_RAW_INTS ALL
                BAN_RAW_FLOATS ALL
                BAN_ARITHMETIC_STATIC_CAST ALL
                BAN_VOID_CAST ALL
                ALLOW_STDEXCEPT OFF
                SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/tests"
                WARNINGS ON
                WARNINGS_AS_ERRORS OFF
            )
        endif()
    endif()
endif()
