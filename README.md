# blackwell-vllm-arch-check

vLLM 도커 이미지가 **현재 GPU에서 실제로 동작할지** 모델 로딩 전에 판별하는 스크립트입니다.

300B급 모델은 가중치를 올리는 데만 20~30분이 걸립니다. 그걸 다 기다린 뒤에 커널 로드 실패로 죽는 대신, 1분 만에 미리 거르자는 것이 이 스크립트의 목적입니다.

Blackwell 세대(B200 / B300 / GB300)에서 특히 필요합니다.

---

## 문제

CUDA 공유 라이브러리 안에는 아키텍처별로 컴파일된 기계어(cubin)가 여러 벌 들어 있습니다. 그런데 두 종류가 있습니다.

| 형태 | 예 | 로드 범위 |
|---|---|---|
| generic | `sm_100` | 같은 major(10.x) 내 **상위 호환**. sm_103에서도 로드됨 |
| arch-specific | `sm_100a` | **sm_100 전용.** sm_103에서 로드 실패 |

B200은 compute capability 10.0(sm_100), **B300은 10.3(sm_103)** 입니다. 같은 "Blackwell"이지만 다릅니다.

vLLM 빌드 설정에 따라 `TORCH_CUDA_ARCH_LIST`에 `10.0`과 `10.0a`가 함께 들어가면 generic `10.0`이 탈락하고 **`sm_100a`만 생성되는** 경우가 있습니다. 그러면 B200에서는 멀쩡히 돌던 이미지가 B300에서는 못 뜹니다.

그래서 "이미지를 받았다"와 "내 GPU에서 돈다"는 별개입니다.

---

## 사용법

```bash
# 도커 이미지 검사
./check-arch.sh ghcr.io/motiftechnologies/vllm:v0.26.0-motif3

# 이미 컨테이너 안이거나 호스트에 vLLM 이 설치된 경우
./check-arch.sh --local
```

출력 예 (B300 × 8, Motif-3 공식 이미지):

```
=== runtime ===
torch       : 2.11.0+cu130 | cuda 13.0
arch_list   : sm_75, sm_80, sm_86, sm_90, sm_100, sm_120
device_cap  : 10.3  (sm_103)
vllm        : 0.26.0 (/usr/local/lib/python3.12/dist-packages/vllm)

=== compiled cubins ===

-- _C_stable_libtorch.abi3.so
     64 sm_100
     53 sm_90
     24 sm_90a
     11 sm_80
      1 sm_89

=== verdict ===
GPU         : sm_103
usable      : sm_100

OK  - 이 이미지는 sm_103 에서 재빌드 없이 동작할 것으로 보입니다.
```

`sm_100a`만 나왔다면 `FAIL`이 뜨고, `TORCH_CUDA_ARCH_LIST`에 `10.3`을 넣어 소스 빌드해야 합니다.

### 수동으로 보고 싶다면

스크립트 없이 한 줄로도 됩니다.

```bash
docker run --rm --gpus all --entrypoint bash <이미지> -c \
  'cd /usr/local/lib/python3.12/dist-packages/vllm; \
   cuobjdump --list-elf _C*.so | rev | cut -d. -f2 | rev | sort | uniq -c'
```

---

## 실측 기록 — B300에서 Motif-3 서빙

이 스크립트를 만들게 된 작업의 결과입니다. 공식 문서에 없는 내용 위주로 정리했습니다.

### 환경

- NVIDIA B300 SXM6 × 8 (compute capability 10.3, 275,040 MiB/장)
- 드라이버 580.178.04 / CUDA 13.0
- 이미지 `ghcr.io/motiftechnologies/vllm:v0.26.0-motif3` (내부: PyTorch 2.11.0+cu130, Python 3.12)
- 모델 `Motif-Technologies/Motif-3` BF16 원본 (155 샤드, 약 784 GiB)

Motif-3 모델카드는 **B200과 H200에서 테스트됨**이라고만 밝히고 B300 언급이 없습니다.

### 1. B300(sm_103) — 재빌드 불필요

공식 이미지의 `_C_stable_libtorch.abi3.so`에 generic `sm_100` cubin이 64개, **`sm_100a`는 0개**. `_moe_C_stable_libtorch.abi3.so`도 같은 패턴입니다. 소스 빌드 없이 그대로 동작합니다.

런타임 로그에서 sm100 커널이 실제로 호출되는 것도 확인했습니다.

```
cutlass___call___vllm...flash_attn...flash_fwd_sm100FlashAttentionForwardSm100
```

### 2. `--reasoning-parser motif` 사용 시 환경변수 필요

모델카드 권장 명령에는 `--reasoning-parser motif`가 들어 있지만, 그대로 실행하면 워커 초기화에서 죽습니다.

```
ValueError: the V1 model runner does not enforce the think-budget min-token lower
bound, so `think_budget_min_tokens` and the immediate-exit kickstart are silently
ignored for this reasoning model. Run with VLLM_USE_V2_MODEL_RUNNER=1, or set
VLLM_USE_V1_FORCE=1 (legacy: MOTIF_USE_V1_FORCE=1) to accept that and run on V1 anyway.
```

터미널에는 아래만 보여서 원인 파악이 어렵습니다. 진짜 원인은 로그 앞쪽 워커 프로세스 출력에 있습니다.

```
Exception: WorkerProc initialization failed due to an exception in a background process.
RuntimeError: Engine core initialization failed. Failed core proc(s): {}
```

**해결**: 컨테이너에 `-e VLLM_USE_V2_MODEL_RUNNER=1` 추가. think-budget 미적용을 감수하고 V1으로 가려면 `VLLM_USE_V1_FORCE=1`.

`--reasoning-parser`를 빼면 이 검사에 걸리지 않고 V1에서 기동되지만, 아래 경고와 함께 cudagraph가 강등됩니다.

```
Motif without speculative decoding does not support FULL cudagraphs
(decode-step logit corruption); downgrading cudagraph_mode FULL_AND_PIECEWISE -> PIECEWISE
```

동작은 안전하나 성능 손해입니다. Motif-3는 MTP(`--speculative-config`)를 켜는 쪽이 기본 구성에 가깝습니다.

### 3. `--attention-backend FLASH_ATTN_MLA`는 B300에서 제외

모델카드의 H200 명령에는 있지만 **B200 명령에서는 빠져 있는** 플래그입니다. B300도 Blackwell이므로 B200 구성을 따릅니다. H200 레시피를 그대로 복사하면 여기서 걸립니다.

### 4. 실행 예시

```bash
docker run -d --gpus all --ipc=host \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -v /path/to/Motif-3:/m:ro -p 8080:8000 \
  --entrypoint vllm ghcr.io/motiftechnologies/vllm:v0.26.0-motif3 \
  serve /m \
    --served-model-name motif3 \
    --trust-remote-code \
    --quantization modelopt_blockfp8 \
    --data-parallel-size 8 --data-parallel-size-local 8 \
    --enable-expert-parallel \
    --enable-auto-tool-choice --tool-call-parser motif --reasoning-parser motif \
    --dtype bfloat16 --gpu-memory-utilization 0.85 \
    --max-model-len 262144 --block-size 128 \
    --host 0.0.0.0 --port 8000
```

짚어둘 점 두 가지입니다.

- **`--ipc=host` 필수.** 기본 `/dev/shm` 64MB로는 멀티프로세스 워커 간 텐서 전달이 실패합니다.
- **`--enable-expert-parallel`이 메모리의 관건.** 384개 전문가를 8랭크에 분산합니다. 이게 없으면 각 랭크가 전체 가중치를 들고 있어야 합니다.

### 5. 그 밖의 관찰

**`--reasoning-parser` 없이 돌리면 `<think>` 블록이 본문에 섞입니다.** `reasoning` 필드는 `null`이 되고, 영어 사고 과정이 답변 앞에 붙습니다.

**`max_tokens`를 넉넉히.** 추론 과정이 토큰을 상당히 소비해 600으로는 `finish_reason: "length"`로 잘렸습니다. 2000 이상을 권합니다.

**아래 경고들은 무해합니다.**

```
nvidia_cutlass_dsl ... UserWarning: Argument aux_data (position 19) cannot be converted to a JitArgument
NamedBarrier wait also arrives on the barrier. Routing call to NamedBarrier.arrive_and_wait()
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='yarn': {'apply_yarn_scaling'}
The pynvml package is deprecated
```

CuTe DSL과 transformers 쪽 잡음이고 기동·추론에 영향 없습니다.

---

## 참고

- [Motif-Technologies/Motif-3](https://huggingface.co/Motif-Technologies/Motif-3) — 모델카드
- [MotifTechnologies/vllm](https://github.com/MotifTechnologies/vllm) — vLLM 포크 (v0.26.0 기반)
- CUDA 아키텍처 접미사(`a` / `f`)의 의미는 NVIDIA CUDA 프로그래밍 가이드의 arch-conditional 관련 항목 참고

## 라이선스

MIT
