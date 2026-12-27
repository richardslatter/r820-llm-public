#pragma once
// JSON schema: what the output parser shares with the grammars.
#include "json.h"

namespace rx {

// the target of "#/a/b" inside root, nullptr if there is none
const Json * schema_ref(const Json & root, std::string_view ref);
// may a value of this schema be a string? Such parameters are written as text (string="true"), others as JSON
bool schema_takes_string(const Json & schema, const Json & root);

} // namespace rx
