#!/usr/bin/env bash

set -euo pipefail

readonly source_root=${1:?usage: prepare_python_overlay.sh SOURCE_ROOT}
readonly overlay_root=/workspace/vllm-python-overlay

[[ -d "$source_root/vllm" ]] || {
  printf 'Missing candidate package: %s/vllm\n' "$source_root" >&2
  exit 1
}

if find "$source_root/vllm" -type f \
    \( -name '*.so' -o -name '*.dylib' -o -name '*.dll' \) -print -quit |
    grep -q .; then
  printf 'Candidate source contains a native library; use a full candidate image.\n' >&2
  exit 1
fi

installed_package=$(python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("vllm")
if spec is None or spec.origin is None:
    raise SystemExit("the image does not contain an installed vllm package")
package = Path(spec.origin).resolve().parent
if "site-packages" not in package.parts:
    raise SystemExit(f"vllm resolves outside site-packages: {package}")
print(package)
PY
)

rm -rf "$overlay_root"
mkdir -p "$overlay_root/vllm"
cp -a "$installed_package/." "$overlay_root/vllm/"

while IFS= read -r -d '' installed_python; do
  relative_path=${installed_python#"$installed_package/"}
  if [[ ! -e "$source_root/vllm/$relative_path" ]]; then
    rm -f "$overlay_root/vllm/$relative_path"
  fi
done < <(find "$installed_package" -type f -name '*.py' -print0)

cp -a "$source_root/vllm/." "$overlay_root/vllm/"

installed_native=$(cd "$installed_package" && find . -type f \
  \( -name '*.so' -o -name '*.dylib' -o -name '*.dll' \) -print0 |
  sort -z | xargs -0 sha256sum)
overlay_native=$(cd "$overlay_root/vllm" && find . -type f \
  \( -name '*.so' -o -name '*.dylib' -o -name '*.dll' \) -print0 |
  sort -z | xargs -0 sha256sum)
[[ -n "$installed_native" && "$installed_native" == "$overlay_native" ]] || {
  printf 'The candidate overlay changed the installed native libraries.\n' >&2
  exit 1
}

printf '%s\n' "$overlay_root"
