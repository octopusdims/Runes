#include <runes/error.hpp>
#include <sstream>

namespace runes {

std::string Error::describe() const {
    std::ostringstream out;
    if (!location.file.empty()) {
        out << location.file << ':' << location.line << ':' << location.column << ": ";
    }
    out << message;
    if (node_id != std::numeric_limits<std::uint32_t>::max()) {
        out << " [node %" << node_id << ']';
    }
    return out.str();
}

} // namespace runes
