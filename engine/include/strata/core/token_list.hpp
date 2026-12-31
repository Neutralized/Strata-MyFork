// strata/core/token_list.hpp - a request's token ids from its text line (`TOKENS 1,2,3` and --tokens).
#pragma once

#include <bit>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <system_error>
#include <vector>

namespace strata::core {

/// The number at `p` (8 readable bytes) when it is 1 to 7 digits and then something else, `digits` their count;
/// -1 for anything else.
inline int32_t short_digits(const char* p, int& digits) {
    if constexpr (std::endian::native != std::endian::little) return -1;
    uint64_t v;
    std::memcpy(&v, p, 8);
    v ^= 0x3030303030303030ull;   // a digit is now 0..9
    // the lowest marked byte is the first that is no digit (a carry only reaches the bytes after it)
    const uint64_t other = ((v + 0x7676767676767676ull) | v) & 0x8080808080808080ull;
    if (other == 0) return -1;
    digits = std::countr_zero(other) >> 3;
    if (digits == 0) return -1;
    v <<= 64 - 8 * digits;        // the digits to the high end, zeros before them
    v = (v * 10) + (v >> 8);
    return (int32_t) ((((v & 0x000000FF000000FFull) * 0x000F424000000064ull) +
                       (((v >> 16) & 0x000000FF000000FFull) * 0x0000271000000001ull)) >> 32);
}

inline bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (s == nullptr) { err = "token list was empty"; return false; }
    // Scan in place with identical comma/whitespace delimiters and [0, INT32_MAX] validation
    // as istringstream, without duplicating a multi-megabyte prompt line on the heap.
    const size_t slen = std::strlen(s);
    if (slen >= 64) out.reserve(slen / 5);
    const char* p = s;
    const char* const end = s + slen;
    auto is_delim = [](unsigned char c) {
        return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    };
    while (p < end) {
        while (p < end && is_delim((unsigned char) *p)) ++p;
        if (p >= end) break;
        if (end - p >= 8) {   // the usual token; any other goes through from_chars below
            int digits = 0;
            const int32_t id = short_digits(p, digits);
            if (id >= 0 && is_delim((unsigned char) p[digits])) {
                out.push_back(id);
                p += digits + 1;
                continue;
            }
        }
        const char* tok_start = p;
        while (p < end && !is_delim((unsigned char) *p)) ++p;
        int32_t id = 0;
        const auto parsed = std::from_chars(tok_start, p, id);
        if (parsed.ec != std::errc{} || parsed.ptr != p || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

} // namespace strata::core
