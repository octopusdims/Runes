#include <runes/dsl.hpp>
void invalid(runes::Var<bool> &a, runes::Var<bool> &b) { (void)(a && b); }
