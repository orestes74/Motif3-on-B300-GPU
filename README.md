# Motif-3 on NVIDIA B300 (Blackwell Ultra)

[Motif-3](https://huggingface.co/Motif-Technologies/Motif-3)(314B MoE, 활성 13.2B)를 **B300 8장**에 vLLM으로 올린 기록입니다.

모델카드의 권장 명령을 그대로 쓰면 B300에서는 기동되지 않습니다. 모델카드에 B300 관련 안내가 없어서 직접 확인해야 했던 지점들을 정리했습니다. 가중치 로딩에만 20~30분이 걸리는 모델이라, 어디서 막히는지 미리 알면 시간이 꽤 절약됩니다.

## TL;DR

| 항목 | 결론 |
|---|---|
| 공식 이미지가 B300(sm_103)에서 도는가 | **돈다. 소스 재빌드 불필요** |
| `--reasoning-parser motif` 사용 | **`VLLM_USE_V2_MODEL_RUNNER=1` 없으면 기동 실패** |
| `--attention-backend FLASH_ATTN_MLA` | **빼야 함** (H200 전용 옵션) |

## 검증 환경

- NVIDIA B300 SXM6 × 8 — compute capability **10.3**, 275,040 MiB/장
- 드라이버 580.178.04 / CUDA 13.0
- 이미지 `ghcr.io/motiftechnologies/vllm:v0.26.0-motif3` (내부: PyTorch 2.11.0+cu130, Python 3.12)
- 모델 `Motif-Technologies/Motif-3` BF16 원본 — 155 샤드, 약 784 GiB

모델카드는 **B200과 H200에서 테스트됨**이라고만 밝히고 있습니다. B300은 같은 Blackwell이지만 compute capability가 다릅니다(10.0 vs 10.3).

---

## 1. 기동 명령

결론부터. 이대로 쓰면 B300 8장에서 올라갑니다.

```bash
docker run -d --name motif3 --gpus all --ipc=host \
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

모델카드와 다른 점은 세 가지입니다.

| | 모델카드 | 여기 |
|---|---|---|
| V2 러너 | 언급 없음 | `-e VLLM_USE_V2_MODEL_RUNNER=1` **추가** |
| 어텐션 백엔드 | H200 명령에 `FLASH_ATTN_MLA` | **제거** (B200 명령 기준) |
| MTP | `--speculative-config` 권장 | 초기 기동에서는 생략 (아래 참고) |

놓치기 쉬운 두 옵션도 짚어둡니다.

- **`--ipc=host` 필수.** 기본 `/dev/shm` 64 MB로는 멀티프로세스 워커 간 텐서 전달이 실패합니다.
- **`--enable-expert-parallel`이 메모리의 관건.** 384개 전문가를 8랭크에 분산합니다. 이게 없으면 각 랭크가 전체 가중치를 들고 있어야 해서 올라가지 않습니다.

기동 확인:

```bash
docker logs -f motif3     # "Application startup complete" × 8
curl localhost:8080/v1/models
```

---

## 2. 막히는 지점 ① — `--reasoning-parser` 와 V2 model runner

모델카드 권장 명령에는 `--reasoning-parser motif`가 들어 있습니다. 그대로 실행하면 워커 초기화 단계에서 죽습니다.

터미널에 보이는 건 이것뿐입니다.

```
Exception: WorkerProc initialization failed due to an exception in a background process.
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

진짜 원인은 **로그 앞쪽 워커 프로세스 출력**에 있습니다.

```bash
docker logs motif3 > /tmp/log 2>&1
grep -n ERROR /tmp/log | head -20
```

```
ValueError: the V1 model runner does not enforce the think-budget min-token lower
bound, so `think_budget_min_tokens` and the immediate-exit kickstart are silently
ignored for this reasoning model. Run with VLLM_USE_V2_MODEL_RUNNER=1, or set
VLLM_USE_V1_FORCE=1 (legacy: MOTIF_USE_V1_FORCE=1) to accept that and run on V1 anyway.
```

### 해결

컨테이너에 환경변수를 추가합니다.

```
-e VLLM_USE_V2_MODEL_RUNNER=1
```

think-budget 미적용을 감수하고 V1으로 가려면 `VLLM_USE_V1_FORCE=1`.

### `--reasoning-parser`를 빼면?

이 검사에 걸리지 않고 V1에서 기동됩니다. 다만 다음 경고와 함께 cudagraph 모드가 강등됩니다.

```
Motif without speculative decoding does not support FULL cudagraphs
(decode-step logit corruption); downgrading cudagraph_mode FULL_AND_PIECEWISE -> PIECEWISE
```

동작은 안전하지만 성능 손해입니다. 그리고 `<think>` 블록이 응답 본문에 그대로 섞여 나옵니다(`reasoning` 필드는 `null`). 영어 사고 과정이 답변 앞에 붙기 때문에, 서비스에 바로 물리기는 어렵습니다.

---

## 3. 막히는 지점 ② — sm_103 커널이 이미지에 있는가

### 왜 문제가 되나

GPU 코드는 세대마다 명령어 집합이 달라서, 같은 함수를 **세대별로 여러 벌 컴파일해 한 파일에 담습니다**(fatbinary). 그런데 두 종류가 있습니다.

| 형태 | 예 | 로드 범위 |
|---|---|---|
| generic | `sm_100` | 같은 major(10.x) 내 **상위 호환**. sm_103에서도 로드됨 |
| arch-specific | `sm_100a` | **sm_100 전용.** sm_103에서 로드 실패 |

B200은 sm_100, **B300은 sm_103**입니다. vLLM 빌드에서 `TORCH_CUDA_ARCH_LIST`에 `10.0`과 `10.0a`가 함께 들어가면 generic `10.0`이 탈락하고 `sm_100a`만 생성되는 경우가 있습니다. 그러면 B200에서 멀쩡하던 이미지가 B300에서는 못 뜹니다.

밖에서는 구분이 안 됩니다. 파일 이름도 크기도 같습니다.

### 확인

[`check-arch.sh`](check-arch.sh)를 쓰거나,

```bash
./check-arch.sh ghcr.io/motiftechnologies/vllm:v0.26.0-motif3
```

직접 한 줄로:

```bash
docker run --rm --gpus all --entrypoint bash <이미지> -c \
  'cd /usr/local/lib/python3.12/dist-packages/vllm; \
   cuobjdump --list-elf _C*.so | rev | cut -d. -f2 | rev | sort | uniq -c'
```

`cuobjdump --list-elf`가 파일에 포함된 cubin 목록을 출력하고, 뒤의 파이프가 아키텍처 조각만 뽑아 셉니다.

### 결과 — 재빌드 불필요

```
     64 sm_100      ← generic. sm_103에서 로드됨
     53 sm_90
     24 sm_90a
     11 sm_80
      1 sm_89
```

**`sm_100a`가 0개**입니다. `_moe_C_stable_libtorch.abi3.so`도 같은 패턴입니다. 소스 빌드 없이 그대로 동작합니다.

런타임에서 실제로 sm100 커널이 호출되는 것도 확인했습니다.

```
cutlass___call___vllm...flash_attn...flash_fwd_sm100FlashAttentionForwardSm100
```

PyTorch 쪽:

```
torch       : 2.11.0+cu130 | cuda 13.0
arch_list   : sm_75, sm_80, sm_86, sm_90, sm_100, sm_120
device_cap  : 10.3  (sm_103)
```

> 참고로 fatbinary에 PTX(중간코드)가 함께 들어 있으면 드라이버가 실행 시점에 JIT 컴파일할 수 있습니다. 다만 vLLM은 용량 때문에 PTX를 빼고 빌드하는 경우가 많아, 이 비상 경로에 기대기는 어렵습니다.

---

## 4. 막히는 지점 ③ — `--attention-backend FLASH_ATTN_MLA`

모델카드의 **H200 명령에는 있지만 B200 명령에서는 빠져 있는** 플래그입니다. B300도 Blackwell이므로 B200 구성을 따릅니다.

H200 레시피를 그대로 복사해 오면 여기서 걸립니다.

---

## 5. 운영 메모

**`max_tokens`를 넉넉히.** 추론 과정이 토큰을 상당히 소비합니다. 600으로 요청했더니 `finish_reason: "length"`로 잘렸습니다. 실사용에서는 2000 이상을 권합니다.

**MTP(self-speculative decoding).** 모델카드는 `--speculative-config '{"model": "...", "num_speculative_tokens": 1}'`를 권하고, 이걸 켜야 FULL cudagraph가 유지됩니다. 다만 B300 + MoE 조합에서 CUDA illegal memory access 사례가 보고돼 있어, 기능 확인을 먼저 끝낸 뒤 별도로 붙여 비교하는 편이 원인 추적에 낫습니다.

**아래 경고들은 무해합니다.** CuTe DSL과 transformers 쪽 잡음이고 기동·추론에 영향 없습니다.

```
nvidia_cutlass_dsl ... UserWarning: Argument aux_data (position 19) cannot be converted to a JitArgument
NamedBarrier wait also arrives on the barrier. Routing call to NamedBarrier.arrive_and_wait()
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='yarn': {'apply_yarn_scaling'}
The pynvml package is deprecated
```

---

## 부록 — `check-arch.sh`

vLLM 도커 이미지가 현재 GPU에서 동작할지 **로딩 전에** 판별합니다. Motif-3에 국한되지 않고 Blackwell 세대 vLLM 이미지 전반에 쓸 수 있습니다.

```bash
./check-arch.sh <이미지>     # 도커 이미지를 검사 (GPU 필요)
./check-arch.sh --local      # 이미 컨테이너 안이거나 호스트에 설치된 경우
```

출력:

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
     ...

=== verdict ===
GPU         : sm_103
usable      : sm_100

OK  - 이 이미지는 sm_103 에서 재빌드 없이 동작할 것으로 보입니다.
```

`sm_100a`만 들어 있으면 `FAIL`이 뜨고, `TORCH_CUDA_ARCH_LIST`에 `10.3`을 포함해 소스 빌드가 필요하다고 안내합니다.

---

## 참고

- [Motif-Technologies/Motif-3](https://huggingface.co/Motif-Technologies/Motif-3) — 모델카드
- [MotifTechnologies/vllm](https://github.com/MotifTechnologies/vllm) — vLLM 포크 (v0.26.0 기반)

## 라이선스

MIT
