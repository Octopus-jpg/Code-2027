#pragma once

#include <iosfwd>
#include "htc/types.hpp"

namespace htc {

// JSON fields are appended to an already-open IM result object.
void write_im_diagnostics_json(std::ostream& out, const IMResult& result);
void write_im_diagnostics_text(std::ostream& out, const IMResult& result);

}  // namespace htc
