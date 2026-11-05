#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string>

namespace runes::metal::detail {

[[nodiscard]] inline std::string from_ns(NSString *text) {
    if (text == nil) {
        return {};
    }
    const char *utf8 = text.UTF8String;
    return utf8 == nullptr ? std::string{} : std::string{utf8};
}

} // namespace runes::metal::detail
