#include <runes/dsl/sugar.hpp>
using namespace runes;

Kernel1D misuse = [](Bool b) {
    $if (b) {
        if (true) return; // runes-lint-error
    } $elif (!b) {
        return; // runes-lint-error
    } $else {
        return; // runes-lint-error
    };
    $if (b) { return [] {}(); }; // runes-lint-error
    $while (b) { return; }; // runes-lint-error
    $loop { return; }; // runes-lint-error
    $for (i, 2u) { return; }; // runes-lint-error
    $if (b) {
        [] { return; }();
        [](auto) { return; }(1);
        $if (b) { $return(); };
    };
    return;
};
