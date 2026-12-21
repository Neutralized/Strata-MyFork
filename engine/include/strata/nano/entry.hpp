// include/strata/nano/entry.hpp - the Nano build's program entry for a NemoChonk-Nano model (src/nano/nano_main.cpp).
// generate.cpp's family switch calls it when --native / --model names a `nemochonk` GGUF (STRATA_NANO builds only).
// WP0: metadata only - reads the shape and the layer table, prints them, returns 0.  WP7 grows it into the engine start.
#pragma once

namespace strata::nano {

/// argv as main() got it.  Returns the process exit code.
int run(int argc, char** argv);

}  // namespace strata::nano
