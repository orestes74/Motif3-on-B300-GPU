#!/usr/bin/env bash
#
# check-arch.sh
#
# vLLM 도커 이미지가 현재 GPU에서 실제로 동작할지 "로딩 전에" 판별합니다.
#
# 왜 필요한가:
#   CUDA 공유 라이브러리 안에는 아키텍처별로 컴파일된 기계어(cubin)가 여러 벌 들어 있습니다.
#   접미사 없는 sm_100 은 같은 major(10.x) 내 상위 아키텍처에서도 로드되지만,
#   접미사 a 가 붙은 sm_100a 는 sm_100 전용이라 B300(sm_103)에서 로드에 실패합니다.
#   이미지를 받았다고 끝이 아니라, 안에 어떤 cubin 이 들었는지 확인해야 합니다.
#
# 사용법:
#   ./check-arch.sh <이미지>     # 도커 이미지를 검사 (GPU 필요)
#   ./check-arch.sh --local      # 이미 컨테이너 안이거나 호스트에 설치된 경우
#
# 예:
#   ./check-arch.sh ghcr.io/motiftechnologies/vllm:v0.26.0-motif3
#   ./check-arch.sh vllm/vllm-openai:latest
#
set -uo pipefail

usage() {
  sed -n '3,20p' "$0" | sed 's/^#\s\?//'
}

INNER_SCRIPT='
set -uo pipefail

echo "=== runtime ==="
python - <<PY
import torch
print("torch       :", torch.__version__, "| cuda", torch.version.cuda)
print("arch_list   :", ", ".join(torch.cuda.get_arch_list()))
try:
    major, minor = torch.cuda.get_device_capability(0)
    print("device_cap  : %d.%d  (sm_%d%d)" % (major, minor, major, minor))
except Exception as exc:
    print("device_cap  : unavailable (%s)" % exc)
PY

VP=$(python -c "import vllm, os; print(os.path.dirname(vllm.__file__))" 2>/dev/null)
if [ -z "$VP" ]; then
  echo
  echo "vllm 패키지를 찾지 못했습니다. 이 이미지에는 vLLM 이 없는 것 같습니다."
  exit 2
fi
echo "vllm        : $(python -c "import vllm; print(vllm.__version__)" 2>/dev/null) ($VP)"

echo
echo "=== compiled cubins ==="
FOUND=0
: > /tmp/_arches
for f in "$VP"/_C*.so "$VP"/_moe_C*.so; do
  [ -e "$f" ] || continue
  FOUND=1
  echo
  echo "-- $(basename "$f")"
  cuobjdump --list-elf "$f" 2>/dev/null \
    | rev | cut -d. -f2 | rev \
    | tee -a /tmp/_arches \
    | sort | uniq -c | sort -rn
done

if [ "$FOUND" -eq 0 ]; then
  echo "확장 모듈(_C*.so)을 찾지 못했습니다."
  exit 2
fi

echo
echo "=== verdict ==="
python - <<PY
import re, torch

try:
    major, minor = torch.cuda.get_device_capability(0)
except Exception:
    print("GPU 를 인식하지 못해 판정을 건너뜁니다. --gpus all 을 주었는지 확인하세요.")
    raise SystemExit(0)

target = "sm_%d%d" % (major, minor)

arches = set()
for line in open("/tmp/_arches"):
    line = line.strip()
    if re.fullmatch(r"sm_\d+[a-z]?", line):
        arches.add(line)

def parse(a):
    m = re.fullmatch(r"sm_(\d)(\d+)([a-z]?)", a)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3)

usable, blocked = [], []
for a in sorted(arches):
    p = parse(a)
    if not p:
        continue
    amaj, amin, suffix = p
    if amaj != major:
        continue
    if suffix == "a":
        # arch-specific: 정확히 같은 아키텍처에서만 로드됨
        (usable if amin == minor else blocked).append(a)
    else:
        # generic / family: 같은 major 안에서 상위 호환
        (usable if amin <= minor else blocked).append(a)

print("GPU         : %s" % target)
print("usable      : %s" % (", ".join(usable) or "(없음)"))
if blocked:
    print("not loadable: %s" % ", ".join(blocked))

print()
if usable:
    print("OK  - 이 이미지는 %s 에서 재빌드 없이 동작할 것으로 보입니다." % target)
else:
    print("FAIL - %s 에서 로드 가능한 cubin 이 없습니다." % target)
    if blocked:
        print("       %s 만 들어 있습니다. arch-specific 바이너리는 상위 호환되지 않습니다." % ", ".join(blocked))
    print("       TORCH_CUDA_ARCH_LIST 에 %d.%d 를 포함해 소스 빌드가 필요합니다." % (major, minor))
    raise SystemExit(1)
PY
'

MODE="docker"
IMAGE=""

case "${1:-}" in
  ""|-h|--help)
    usage
    exit 0
    ;;
  --local)
    MODE="local"
    ;;
  *)
    IMAGE="$1"
    ;;
esac

if [ "$MODE" = "local" ]; then
  bash -c "$INNER_SCRIPT"
  exit $?
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "docker 를 찾을 수 없습니다. 컨테이너 안이라면 --local 로 실행하세요." >&2
  exit 2
fi

TMP="$(mktemp -t check-arch-XXXXXX.sh)"
trap 'rm -f "$TMP"' EXIT
printf '%s\n' "$INNER_SCRIPT" > "$TMP"
chmod +r "$TMP"

echo "image       : $IMAGE"
docker run --rm --gpus all \
  -v "$TMP":/check-arch-inner.sh:ro \
  --entrypoint bash "$IMAGE" /check-arch-inner.sh
