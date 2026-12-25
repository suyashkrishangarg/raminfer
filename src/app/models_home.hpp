#pragma once
#include <filesystem>

namespace winfer {

// Folder of the running executable.
std::filesystem::path exe_folder();

// Where downloads go and the first place models are looked for:
//   1. $RAMINFER_MODELS
//   2. ./models, when it exists (the portable layout: a models folder next to where you work)
//   3. the folder named in models-folder.txt next to the executable (written by the installers), relative to it
//   4. ./models
std::filesystem::path models_home();

} // namespace winfer
