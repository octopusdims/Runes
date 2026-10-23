#include <runes/dsl.hpp>

struct Record {
    float value;
};
RUNES_STRUCT(Record, value);
void invalid(const runes::Value<Record> &record) { (void)runes::bitcast<std::uint32_t>(record); }
