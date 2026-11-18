if(TARGET Runes::Algorithms)
    runes_add_dsl_suite(algorithms algorithms_tests.cpp)
    target_link_libraries(runes-algorithms-tests PRIVATE Runes::Algorithms)
endif()
