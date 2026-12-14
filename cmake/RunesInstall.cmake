get_property(_runes_install_targets GLOBAL PROPERTY RUNES_INSTALL_TARGETS)
set(RUNES_AVAILABLE_COMPONENTS)
foreach(_runes_target IN LISTS _runes_install_targets)
    get_target_property(_runes_component ${_runes_target} EXPORT_NAME)
    list(APPEND RUNES_AVAILABLE_COMPONENTS ${_runes_component})
    install(TARGETS ${_runes_target}
        EXPORT Runes${_runes_component}Targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(EXPORT Runes${_runes_component}Targets
        FILE Runes${_runes_component}Targets.cmake
        NAMESPACE Runes::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)
endforeach()
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES cmake/RunesLLVM.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)
install(FILES LICENSE README.md
    DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/Runes)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/third_party/licenses/" DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/Runes/licenses)
install(FILES
    docs/README.md
    docs/build.md
    docs/api.md
    docs/dsl.md
    docs/debugging.md
    docs/dispatch.md
    docs/textures.md
    docs/shader-writing.md
    docs/structs.md
    docs/autodiff.md
    docs/algorithms.md
    docs/native-interop.md
    docs/runtime.md
    docs/graphics.md
    docs/architecture.md
    docs/optimization.md
    docs/backends.md
    docs/precision.md
    docs/subgroups.md
    docs/compute.md
    docs/examples.md
    DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/Runes/docs)

# Build and installed consumers share the same component dependency graph.
set(RUNES_COMPONENT_METADATA "")
foreach(target IN LISTS _runes_install_targets)
    get_target_property(component ${target} EXPORT_NAME)
    set(dependencies)
    foreach(property LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
        get_target_property(links ${target} ${property})
        foreach(link IN LISTS links)
            string(REGEX MATCHALL "Runes::[A-Za-z0-9_]+" references "${link}")
            foreach(reference IN LISTS references)
                string(REPLACE "Runes::" "" dependency "${reference}")
                list(APPEND dependencies ${dependency})
            endforeach()
        endforeach()
    endforeach()
    list(REMOVE_DUPLICATES dependencies)
    get_target_property(external ${target} RUNES_EXTERNAL_DEPENDENCIES)
    if(NOT external)
        set(external "")
    endif()
    string(APPEND RUNES_COMPONENT_METADATA "set(_runes_deps_${component} ${dependencies})\n")
    string(APPEND RUNES_COMPONENT_METADATA "set(_runes_external_${component} ${external})\n")
endforeach()

configure_package_config_file(
    cmake/RunesConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/RunesConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/RunesConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/RunesConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/RunesConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Runes)
